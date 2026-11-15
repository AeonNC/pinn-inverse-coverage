"""Minimal reverse-mode automatic differentiation on NumPy arrays.

Only what the PINN losses for Problems B and C need: +, -, *, @, tanh, sum, mean.
Broadcasting is supported (gradients are summed back to the operand's shape).
Checked against finite differences in gradcheck_bc.py.
"""
import numpy as np


def _unbroadcast(g, shape):
    while g.ndim > len(shape):
        g = g.sum(0)
    for i, s in enumerate(shape):
        if s == 1 and g.shape[i] != 1:
            g = g.sum(i, keepdims=True)
    return g


class V:
    __slots__ = ("val", "grad", "parents")
    __array_ufunc__ = None  # make ndarray (op) V defer to V's reflected operators

    def __init__(self, val, parents=()):
        self.val = np.asarray(val, float)
        self.grad = None
        self.parents = parents  # tuple of (V, vjp: upstream grad -> grad for that parent)

    # --- arithmetic ---
    def __add__(self, o):
        o = o if isinstance(o, V) else V(o)
        a, b = self, o
        return V(a.val + b.val, ((a, lambda g: _unbroadcast(g, a.val.shape)),
                                 (b, lambda g: _unbroadcast(g, b.val.shape))))

    __radd__ = __add__

    def __neg__(self):
        return V(-self.val, ((self, lambda g: -g),))

    def __sub__(self, o):
        return self + (-(o if isinstance(o, V) else V(o)))

    def __rsub__(self, o):
        return V(o) - self

    def __mul__(self, o):
        o = o if isinstance(o, V) else V(o)
        a, b = self, o
        return V(a.val * b.val, ((a, lambda g: _unbroadcast(g * b.val, a.val.shape)),
                                 (b, lambda g: _unbroadcast(g * a.val, b.val.shape))))

    __rmul__ = __mul__

    def __matmul__(self, o):
        a, b = self, o
        return V(a.val @ b.val, ((a, lambda g: g @ b.val.T), (b, lambda g: a.val.T @ g)))

    def tanh(self):
        t = np.tanh(self.val)
        return V(t, ((self, lambda g: g * (1 - t * t)),))

    def sum(self):
        s = self.val.shape
        return V(self.val.sum(), ((self, lambda g: np.broadcast_to(g, s).copy()),))

    def mean(self):
        s, n = self.val.shape, self.val.size
        return V(self.val.mean(), ((self, lambda g: np.broadcast_to(g / n, s).copy()),))

    @property
    def T(self):
        return V(self.val.T, ((self, lambda g: g.T),))

    # --- backward ---
    def backward(self):
        order, seen = [], set()
        stack = [(self, False)]
        while stack:  # iterative topological sort
            v, done = stack.pop()
            if done:
                order.append(v); continue
            if id(v) in seen:
                continue
            seen.add(id(v))
            stack.append((v, True))
            for p, _ in v.parents:
                if id(p) not in seen:
                    stack.append((p, False))
        for v in order:
            v.grad = None
        self.grad = np.ones_like(self.val)
        for v in reversed(order):
            if v.grad is None:
                continue
            for p, vjp in v.parents:
                g = vjp(v.grad)
                p.grad = g if p.grad is None else p.grad + g
