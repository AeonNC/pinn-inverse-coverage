"""Check hand-derived PINN gradients against central finite differences."""
import numpy as np

import pinn
import problem_a as pa

rng = np.random.default_rng(0)
xo, yo = pa.make_data(8, 0.05, rng)
prob = pinn.InverseProblem(xo, yo, w_p=1.0, w_d=3.0, obs_weights=rng.integers(0, 3, 8))
p = pinn.init_params(rng)
p[: pinn.H * 2] += 0.3 * rng.standard_normal(pinn.H * 2)  # non-zero biases
_, g = prob.loss_grad(p)
fd = np.zeros_like(p)
h = 1e-6
for i in range(len(p)):
    e = np.zeros_like(p); e[i] = h
    fd[i] = (prob.loss_grad(p + e)[0] - prob.loss_grad(p - e)[0]) / (2 * h)
rel = np.abs(g - fd) / np.maximum(1e-8, np.abs(fd) + np.abs(g))
scaled = np.abs(g - fd).max() / np.abs(g).max()
print(f"params={len(p)}  max rel err={rel.max():.2e}  max abs err={np.abs(g - fd).max():.2e}"
      f"  max err / max|grad|={scaled:.2e}")
# FD round-off floor is ~eps/h ~ 1e-10 absolute, so judge errors relative to the gradient scale
assert scaled < 1e-6, "gradient check FAILED"
print("gradient check passed")
