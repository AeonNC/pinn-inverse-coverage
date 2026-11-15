# PINN coverage study — code, results, paper assets (rebuilt and revised 15 Nov 2026)

Pure NumPy/SciPy, CPU only. Seed 20261115. Every run is resumable (one JSON line per replicate).

```
src/problem_a.py, pinn.py, classical.py   Problem A (hand-derived gradients, FD + Newton + branch continuation)
src/ad.py, net.py                         small reverse-mode autodiff + MLP with input derivatives (Problems B, C)
src/problem_b.py, problem_c.py            Problems B and C, incl. classical solvers (exact / Crank-Nicolson)
src/laplace.py                            Laplace intervals (exact Hessian, eigen-cutoff grid)
src/gradcheck.py, gradcheck_bc.py         finite-difference gradient checks
src/run_followups.py                      Problem A cells H (sigma .05) and N (sigma .10)
src/run_revision_a.py ph|tol|T|pb32       physics-heavy gap, tolerance sweep, 32 sensors, pairs M=32
src/run_laplace_a.py H|N|T                Laplace at w_p=1 and after continuation
src/run_bc.py B8|B32|C3|C6|CA             Problems B, C, and the C bias ablation
src/timing_bench.py                       clean single-process timings used in the paper
src/make_paper_assets.py                  all numbers/tables/figures from results/ (writes to ../paper)
```
Reproduce (2 cores, about 5 h in total): run the scripts above in that order, then `python make_paper_assets.py`.

## Requirements
Python 3.10+, `numpy`, `scipy`, `pandas`, `matplotlib`. No GPU, no deep-learning framework.

## Results
`results/` holds every per-replicate result used in the paper (one JSON line or CSV row per replicate), the clean timing benchmark (`timing_bench.csv`) and the summary (`summary_paper.csv`).
