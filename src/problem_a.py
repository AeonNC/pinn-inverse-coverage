"""Problem A: beta*u'' + k*tanh(u) = f on [-L, L], u(+-L) known.

Truth u = sin^3(6x), k = 0.7, beta = 0.01, L = 0.7 (EFI-PINN equation family).
"""
import numpy as np

BETA = 0.01
L = 0.7
K_TRUE = 0.7


def u_true(x):
    return np.sin(6 * x) ** 3


def u_true_xx(x):
    s, c = np.sin(6 * x), np.cos(6 * x)
    return 108.0 * s * (2 * c ** 2 - s ** 2)


def forcing(x, k=K_TRUE):
    return BETA * u_true_xx(x) + k * np.tanh(u_true(x))


# boundary values and the linear lift g(x) that satisfies them
UL, UR = u_true(-L), u_true(L)


def lift(x):
    return UL + (UR - UL) * (x + L) / (2 * L)


def sensors(n_obs):
    """Evenly spaced interior sensor locations (boundaries are known exactly)."""
    return np.linspace(-L, L, n_obs + 2)[1:-1]


def collocation(n_col=100):
    return np.linspace(-L, L, n_col + 2)[1:-1]


def make_data(n_obs, sigma, rng):
    xo = sensors(n_obs)
    yo = u_true(xo) + sigma * rng.standard_normal(n_obs)
    return xo, yo
