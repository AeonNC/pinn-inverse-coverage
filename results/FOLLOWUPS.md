# Coverage pilot — follow-ups 1, 2, 5 (+ setup for 3)

15 Nov 2026 · CPU only (2 cores, ~96 min) · Problem A only (β u″ + k tanh u = f, true k = 0.7), 8 sensors, R = 100 per cell.
All numbers come from `results/summary_followups.csv` and `timing_followups.csv`. Coverage CIs are Wilson 95%; at R = 100 they span about ±0.05–0.10.
Tags: **Fact** = measured here · **Inference** = reasoning from the measurements · **Speculation** = untested.

## 0. Code rebuilt — what changed from the original pilot

The original zip never reached the PINN folder, so I rebuilt the code from the report spec (`04_code/coverage_pilot/`). The checks it passed:
gradient check (max error / max |grad| = 1.6e-9), FD solver error 1.14e-4 (report: 1.2e-4), noise-free PINN recovers k = 0.69999.

Two implementation facts are new and belong in any write-up:
- **The forward problem has several solution branches.** With β = 0.01 the linearised operator is indefinite. Newton started from a straight-line guess reaches the true branch only near k ≈ 0.7; at k = 1.0 it lands on a solution 7.7 away. The classical fit therefore uses a global grid search over k (offset, so 0.7 is not a grid point) and then follows one branch by continuation. [Fact]
- **The deep ensemble collapsed further than in the pilot.** Coverage was 0.00, against 0.16 in the pilot, and the median width was 1e-4 against about 1e-3. My L-BFGS stopping tolerance is tighter, so all members converge to the same minimum. [Fact; mechanism Inference · High]. This strengthens pilot finding F1: ensemble spread measures how precise the optimiser is, not how uncertain the parameter is.

## 1. Results

| Cell | Method | Coverage [95% CI] | Median width | RMSE of k | Sec / replicate |
|---|---|---|---|---|---|
| σ = 0.05 | Classical Wald | 0.98 [0.93, 0.99] | 0.055 | 0.0110 | 0.37 |
| | Classical profile | 0.98 [0.93, 0.99] | 0.055 | 0.0110 | (same fit) |
| | PINN point (w_p = w_d = 1) | — | — | 0.0153 | 1.1 |
| | PINN σ-aware (w_d = 1/σ²) | — | — | 0.0326 | ~1.1 |
| | PINN physics-heavy (w_p = 100) | — | — | 0.646 (40/100 wrong branch); 0.0116 on the other 60 | ~1.1 |
| | Deep ensemble, M = 8 | **0.00** [0.00, 0.04] | 0.0001 | 0.0153 | 8.8 |
| | Pairs bootstrap, M = 8 | **0.80** [0.71, 0.87] | 0.051 | 0.034 | 8.8 |
| | Residual bootstrap, M = 32 | **0.61** [0.51, 0.70] | 0.023 | 0.0130 | 21.8 |
| σ = 0.10 | Classical Wald | 0.93 [0.86, 0.97] | 0.102 | 0.0267 | 0.44 |
| | Classical profile | 0.93 [0.86, 0.97] | 0.100 | 0.0267 | (same fit) |
| | PINN point | — | — | 0.0325 | 1.2 |
| | Pairs bootstrap, M = 8 | **0.85** [0.77, 0.91] | 0.115 | 0.044 | 9.2 |
| | Pairs bootstrap, M = 32 | 0.94 [0.88, 0.97] | 0.143 | 0.028 | 37.3 |
| | Pairs bootstrap, M = 32, percentile | 0.91 [0.84, 0.95] | 0.124 | 0.028 | (same) |
| | Residual bootstrap, M = 32 | **0.58** [0.48, 0.67] | 0.049 | 0.029 | 23.1 |

Figure: `results/fig_coverage_followups.png`.

**Reproduction check against the pilot (R = 50):** the classical method gave 0.96 → 0.98 and 0.94 → 0.93. The pairs bootstrap with M = 8 gave 0.90 → 0.80 and 0.84 → 0.85. All overlap within the CIs. The deep ensemble differs (0.16 → 0.00), for the reason explained in §0. [Fact]

## 2. Findings

**G1 — Follow-up 1 (loss weighting). Up-weighting the data makes things worse. Up-weighting the physics closes the accuracy gap but creates wrong-branch minima.**
σ-aware weighting (data ×1/σ² = ×400) doubled the PINN's RMSE (0.0326 vs 0.0153). Physics-heavy weighting (w_p = 100) matched the classical RMSE on 60/100 replicates (0.0116 vs 0.0110). On the other 40/100 it converged to a different solution branch: 32 of those landed at k ≈ 1.30–1.36 and 8 between 1.5 and 3.3. [Fact · High]
So the pilot's 1.2–1.8× RMSE gap is a weighting effect. Weighting physics more heavily removes the gap but makes the loss landscape multimodal, and the default weight 1 gives up accuracy to stay on the right branch. [Inference · Moderate]
This one-parameter problem has a real accuracy-versus-robustness trade-off. Untested: whether data misfit would flag the wrong-branch fits (I didn't save their losses), and whether curriculum or continuation in w_p avoids them. [Speculation]

**G2 — Follow-up 2 (bootstrap size and type).**
- *Pairs bootstrap: M = 8 is too few members; M = 32 fixes it.* At σ = 0.10, coverage rose from 0.85 [0.77, 0.91] to 0.94 [0.88, 0.97]. The intervals were 40% wider than classical and cost about 85× more (37 s vs 0.44 s). [Fact · High]
  Part of the M = 8 shortfall is the ±1.96·sd rule applied to an sd estimated from 8 members. Replacing 1.96 with the t₇ quantile raises coverage to 0.84 (σ = 0.05) and 0.89 (σ = 0.10) but doesn't reach 0.95. [Fact for the numbers; mechanism Inference · Moderate]
  Pilot finding F2 should be restated as "M = 8 is too small", not "bootstrap fails with few sensors". M = 32 at σ = 0.05 wasn't run.
- *The residual bootstrap fails badly (0.58–0.61), and the cause is identified.* The PINN's RMS data residual was 0.020 at a true σ of 0.05, a median of 0.46× the classical residual. With 481 weights and 8 sensors, the soft physics term lets the network partly fit the noise, so resampled residuals understate the noise. Control experiment: the same warm-started refits with noise at the *true* σ gave a median width of 0.053, close to the classical 0.055. So warm starting is not the cause (10 replicates × 32). [Fact · High]
  **Consequence:** any PINN UQ that estimates σ from the PINN's own residuals inherits this shrinkage of about 2×. That includes a residual bootstrap and a Laplace approximation with σ̂ from residuals. [Inference · High]

**G3 — Follow-up 5 (R = 100).** The classical method was calibrated in both cells. The pairs bootstrap with M = 8 under-covers in both, and its CI now excludes 0.95 at σ = 0.05 as well as at σ = 0.10. [Fact · High]

## 3. Follow-up 3 (Laplace) — your part
`src/laplace.py` computes the 482×482 loss Hessian at each saved point fit (about 0.24 s each). `laplace_interval_k()` is left as a TODO for you. `analyze_followups.py` picks it up automatically and adds a `laplace_k` row for both cells, with no retraining needed. Things to know before you write it:
- G2 says σ̂ taken from PINN residuals is about 2× too small.
- The Hessian has small negative eigenvalues (around −1e-5) along flat weight directions, so a marginal variance [H⁻¹]_kk needs a pseudo-inverse or damping.

## 4. What this changes for the paper question
Taken together, the pilot and these follow-ups give one consistent account:
1. The three cheap PINN UQ routes each fail, for different and now identified reasons: optimiser spread (deep ensembles), too few members (M = 8 bootstrap), and residual shrinkage (residual bootstrap).
2. The one PINN route that works, a pairs bootstrap with M = 32, costs about 85× the classical method.
3. The classical method is calibrated.
4. Loss weighting trades accuracy against wrong-branch failures.

That is more mechanistic than the pilot alone. It is still 1D, one parameter and one equation, so the generalisation is Inference · Low. My assessment of "workshop / short conference paper, not yet a journal paper" stands, but the conference case is stronger now. [Inference · Moderate]

## 5. Reproduce
`cd 04_code/coverage_pilot/src` → `python gradcheck.py` → `WORKERS=2 python run_followups.py H` (~36 min) → `WORKERS=2 python run_followups.py N` (~60 min) → `python analyze_followups.py`. Seed 20261115.
