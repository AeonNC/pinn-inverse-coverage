"""Finite-difference check of the autodiff gradients for Problems B and C."""
import numpy as np
import net, problem_b as pb, problem_c as pc

rng = np.random.default_rng(0)
x, t, y = pc.make_data(3, 0.05, rng)
for name, prob in [("C", pc.InverseProblem(x, t, y, obs_weights=[1, 2, 0, 1, 1, 3, 1, 0, 1])),
                   ("B", pb.InverseProblem(*pb.make_data(8, 0.02, rng)))]:
    f = net.loss_grad_fn(prob)
    p = prob.net.init(rng, prob.phys_ranges) + 0.1 * rng.standard_normal(prob.net.n_params)
    L, g = f(p)
    idx = rng.choice(len(p), 40, replace=False).tolist() + [len(p) - 1]
    fd = np.array([(f(p + 1e-6 * np.eye(len(p))[i])[0] - f(p - 1e-6 * np.eye(len(p))[i])[0]) / 2e-6 for i in idx])
    print(name, "P =", len(p), "max rel err =", np.max(np.abs(fd - g[idx])) / np.max(np.abs(g[idx])))
