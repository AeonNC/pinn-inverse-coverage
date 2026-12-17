# Handling-editor critique: planned real-data-only version (PINN vs classical intervals for lambda in y = A exp(-lambda t))

Date of review: 17 Dec 2026. Reviewer stance: adversarial, not polite. Files read: real_data/PROTOCOL_real_only.md, RESULTS_real_only.md, windows.py, window_pinn.py, segment_fit.py, events.json, windows.json, window_pinn_*.json, nai/nai_reduce.js, gm_daily.js, the four problem_*.py, common/{net,laplace,ad}.py, the daily_* files, classical_*.json/segment_fit.json, README_revision.md, git log, old manuscript text /tmp/paper/clean.txt, project docs (editor-comments log; real-data-only run results).
Evidence labels: [V] = verified by me by running code or reading the file; [I] = inference; [U] = unverified (could not check; raw files are not on disk and I did not download the 160-200 MB Mendeley files). Scratch scripts were in /tmp/scratch_ed (nothing in the repo was modified except this report).

Numbers I computed myself (all [V], from the committed daily files and JSONs):
* PINN point estimate vs least squares, 81 windows: max |lambda_PINN - lambda_LS| / se_LS = 0.018.
* Deep-ensemble sd / classical se: median 5e-4 (range 1.6e-5 to 6.8e-3). Marginal-Laplace se / classical se: median 0.993 (0.992-1.01). Conditional-Laplace se / classical se: median 0.048. Pairs-bootstrap sd / classical se: median 0.91 (0.26-1.98).
* Hessian eigenvalues: n_neg = 246-253 of 483 parameters in every window.
* Over all 81 windows (not independent): Wald 10, profile 10, deep8 0, pairs8 9 (1.96 sd) , Laplace-cond 1, Laplace-marginal 10.
* Residual diagnostics per window (L = 60): lag-1 autocorrelation 0.43 (Tl), 0.65 (Sr), 0.52 (Mn fixed), 0.56 (Co tracked); chi2/dof against the Poisson variance: 9 (Tl), 4.6 (Sr), 175 (Mn fixed), 153 (Mn tracked), 61 (Co tracked), 10 (Co fixed). Between-window sd of lambda-hat is 3 to 35 times the mean OLS se (Tl L=60: 0.0063 vs 0.0020; Sr L=60: 0.047 vs 0.0014; Mn L=60: 0.021 vs 0.0030; Co tracked L=60: 0.023 vs 0.0019).
* Full records: Tl-204 lambda-hat 0.17184 vs ref 0.18323 (-6.2 %); 30-day block bootstrap (0.1709, 0.1727); segmented fit has level steps of -2.0 %, +8.3 %, -3.3 % at the three gap midpoints. Sr-90 lambda-hat -0.0047 (ref 0.0240); 30-day block interval (-0.014, 0.0043). Mn-54 0.8252 / segmented 0.8243 vs 0.8109. Co-60 (computed by me, no script or JSON exists in the repo): tracked 0.13828 (+5.2 %), tracked + one step at day 71.035 gives 0.13194 se 0.00006 (+0.33 %, z = +7), fixed 0.14659 (+11.5 %); lag-1 residual autocorrelation 0.99, chi2/dof vs Poisson 534; the day-70 jump of -1.2 % is the largest day-to-day change in the series.
* Tl-204 dead-time check: fitting m = n/(1 + n tau) with lambda fixed at the reference gives tau = 385 us with SSE 17.69 against 17.56 for the free-lambda OLS fit; with lambda free the lambda-tau correlation is 0.9996 and tau = 30 +/- 209 us. So a 385 us dead time reproduces the Tl-204 bias and cannot be distinguished from it in these data.
* Sr-90 information content: Poisson-only se of lambda is 2.7 % of lambda_ref at 60 d, 1.0 % at 120 d, 0.3 % at 283 d, while the signal (decline of the rate) is 0.39 %, 0.78 %, 1.8 %.
* Monte Carlo (iid Gaussian, ideal case, pairs-style interval centred on the mean of M replicates with 1.96 sd): coverage 0.894 for M = 8 and 0.937 for M = 32; with t_{M-1} sqrt(1+1/M) it is 0.950 in both cases.

---

## A. Study design validity

**A1 [Critical] The estimand is not defined, and "coverage of lambda_ref" in one realisation per record is not a coverage probability.**
Where: PROTOCOL_real_only.md "Primary question" and "Design"; RESULTS_real_only.md header.
Problem: Frequentist coverage is a probability over repeated draws from a known data-generating process. A real record is one realisation of a process that includes drift, steps and background changes. Windows are different times of the same detector, each with its own local systematic error, not replicates. For a misspecified model an interval method targets the pseudo-true parameter of the working model, which is not lambda_ref. So "k of N windows contain lambda_ref" measures bias of the measurement chain plus width of the interval, and nothing about whether a method is calibrated. Your own results say this (z means from -29 to +39; bias is the same sign in every Tl-204 window).
Why rejected: the title/abstract promise of a "coverage comparison" is not supported by the design; a reviewer will say it is an accuracy test against a table value.
Fix: (i) rename the question: "do intervals built under the iid-noise model contain the external reference, and by how many standard errors do they miss?"; (ii) make the primary endpoint the distribution of z_i = (lambda_i - lambda_ref) / sqrt(se_i^2 + sigma_ref^2) and an excess-variance (Birge-ratio-type) estimate per record, not the 0/N counts; (iii) keep coverage only as descriptive; (iv) state explicitly that a miss can come from the chain and the data cannot separate chain from method. Effort: 1-2 days of rewriting plus 1 day for the z/excess-variance analysis.

**A2 [Critical] The effective number of independent trials is 4 (Tl, Sr, Mn, Co), and for any single record about 1.**
Where: RESULTS table (81 windows in total); "Wilson 95%" statements.
Problem: mn54_fixed/mn54_tracked and co60_fixed/co60_tracked are the same spectra re-reduced; L = 60/120/180 windows are nested (a 120-d window is two 60-d windows); windows share one detector, one source, one environment, and serial residual correlation is 0.4-0.99. Pooling 81 windows (0/81 for deep8) gives a Wilson interval that is meaningless. Even independent windows would give Wilson (0, 0.39) for 0/6.
Why rejected: any statement of the form "method X covers in 12 % of windows" will be called pseudo-replication.
Fix: report per record, never pooled across L or across reductions; give the count of independent records (4, plus C-14 if done); say plainly that no ranking of methods by coverage is possible; if a coverage claim is wanted at all, the only honest route is more independent real records (other detectors/sources in the same deposit, or other public decay data sets, see F). Effort: 0.5 day to rewrite; weeks to add data.

**A3 [Critical] Sr-90 (and to a lesser extent Tl-204 and 60-d windows) cannot test anything.**
Where: sr90 rows; RESULTS "rel. bias -101 %, -155 %".
Problem: expected rate decline 0.39 % in 60 d and 1.8 % in the whole 283 d record, against real drift of several per cent (chi2/dof vs Poisson 5 to 185; r1 up to 0.99; second-half level 1.3 % above the first-half extrapolation per your own log). lambda-hat is negative in 2 of 4 windows at L = 60 and in both L = 120 windows. A valid interval that is honest about the drift would be several times wider than 0.024 and would contain lambda_ref and 0 alike, so a "hit" would carry no information, and a "miss" is again drift. Wilson CIs at n = 1, 2, 4 are uninformative by construction.
Why rejected: reporting Sr-90 windows as coverage evidence is padding.
Fix: keep Sr-90 only as a documented "low-information control" (what interval width would be needed to cover, and what Delta-lambda is detectable with block/HAC inference), or drop it from the coverage endpoint. Compute the minimum detectable lambda for every window length from the HAC se. Effort: 0.5 day.

**A4 [Major] The C-14 "null control" does not test what is intended.**
Where: PROTOCOL table row C-14; RESULTS "Not done".
Problem: lambda_ref = 1.2e-4 /y is indistinguishable from 0; an interval covering it only shows the interval is wider than 1e-4, and a miss would be a drift artefact in a liquid-scintillation counter (quench, temperature, background, photomultiplier ageing). It is a useful control for the measurement chain, not for interval construction, and is not done. The protocol lists it as part of the design, so "not done" is a protocol deviation if the paper is written without it.
Fix: reduce it (counts/30 min, same daily rule), report lambda-hat and block/HAC interval against 0, and use it to estimate the drift floor of the apparatus: the same detector class, no decay, so any apparent lambda is chain. Better still, analyse each record with a no-decay model first to calibrate drift. Effort: 1 day (raw-to-daily script plus fit) once the file can be downloaded; the shell cannot reach Mendeley, so this needs a browser session again.

**A5 [Major] No primary hypothesis or primary cell is designated; ranking by coverage rewards width.**
Where: PROTOCOL "Endpoints per (method, L)".
Problem: 6 record variants x 3 L x 6 methods = 108 cells with no primary endpoint. Coverage alone is maximised by a wide interval; the old paper used interval scores and width ratios and the protocol drops both. With the real data all methods have the same centre (PINN = LS, [V]), so differences are purely width.
Fix: define one primary cell (e.g. each record, full length, intervals compared by z-score and by Winkler interval score), keep the rest as secondary; report widths (the median width column exists for classical only; none for the PINN columns in RESULTS). Effort: 0.5 day.

---

## B. Statistical issues

**B1 [Critical] All six constructions assume iid homoscedastic Gaussian noise that the data visibly violate; the 0/N result follows from this alone.**
Where: windows.py classical_fit calls (OLS with s2 = SSE/(n-2)); window_pinn.py; problem_*.py classical_fit docstring; protocol.
Problem [V]: lag-1 r = 0.4-0.99; Durbin-Watson mostly < 1; chi2/dof vs Poisson up to 230; OLS se is 1/3 to 1/35 of the real between-window scatter. A "calibrated" method does not exist for this error model. The sd_poisson returned by every loader is not used in the window analysis, and the strict-Poisson variant exists only in full-record scripts (se_pois, which is 4-5 times smaller still).
Why rejected: conclusion "intervals miss" is a statement about an invalid error model, not about PINNs.
Fix: add comparators that model the dependence: Newey-West/HAC se, AR(1) or ARMA GLS (nlme-style), a moving-block or stationary bootstrap of residuals (you have it for full records: classical_*.py block intervals; extend to windows), quasi-Poisson with estimated dispersion, and a Gaussian-process or random-walk level model. Report whether the PINN constructions can be given the same treatment (block-resampled pairs bootstrap). Effort: 2-3 days.

**B2 [Critical] The PINN constructions are numerically identical to least squares in this setting; the comparison adds no information.**
Where: window_pinn.py, common/net.py, window_pinn_*.json, RESULTS PINN columns.
Problem [V]: PINN point = LS point to 0.02 se in all 81 windows; deep-ensemble sd is 5e-4 se (it measures optimiser tolerance; this reproduces the old paper's own finding, so it is not new); marginal Laplace se = 0.993 x OLS se (i.e. the Gauss-Newton Wald interval with 1.96); conditional Laplace is 0.05 x se (ignores the network-amplitude correlation, 20x too short by construction); pairs bootstrap is a (noisy) resampling of the same LS fit. The 0/81 deep-ensemble coverage is a statement about stopping tolerance.
Why rejected: a reviewer will ask what is "PINN" in a one-observable ODE with a free amplitude and a free network; the physics residual forces the network to an exponential and the data term fits the exponential, i.e. nonlinear LS.
Fix: either (a) say this up front and recast the study as "PINN intervals reduce to classical ones or to degenerate ones in this regime" (a negative, honest result), or (b) design a case in which the PINN differs (misspecified or drifting model where the network absorbs the drift: add an observation model with a free baseline or slow function; compare to a classical fit of the same model). Effort: (a) 0.5 day; (b) 1-2 weeks.

**B3 [Major] Ensemble and bootstrap interval construction is wrong at M = 8.**
Where: window_pinn.py ens(), line 98 (m +/- 1.96 s, ddof=1), reused for pairs8; RESULTS.
Problem [V]: the interval is centred on the mean of the 8 bootstrap fits (not on the point estimate), uses 1.96 not a t quantile, and s from 8 members has ~27 % relative error. My simulation with ideal iid members gives a ceiling of 0.894 coverage at M = 8; with t_7 sqrt(1+1/8) = 2.51 it is 0.950. So the pairs8 column is built to under-cover even in the best case. Also pairs resampling treats days as exchangeable, which is wrong for r1 up to 0.99.
Fix: percentile or basic bootstrap with B >= 200 (cost: 12 s per window per fit in this NumPy code, so B = 200 is about 40 min per window; run only on the primary cells), centre on the point estimate, block-resample. Effort: 1-2 days compute plus code.

**B4 [Major] Laplace validity is not established and the table reports the least defensible variant.**
Where: RESULTS note ("Laplace column uses se_cond ... 1.96"); common/laplace.py; window_pinn.py line ~123.
Problem [V]: every Hessian has 246-253 negative eigenvalues out of 483 (finite-difference Hessian of a flat loss, h = 1e-5, symmetrised), so the point is not a strict minimum and the pseudo-inverse with tau is not a Laplace approximation in the strict sense. The reported column (se_cond) is 0.05 of the LS se and equals the "collapse" case of the old paper; the marginal variant (which equals the Wald interval, so is the more interesting number) is relegated to the JSON. Quantile is 1.96 while the protocol said Wald uses t_{n-2} and laplace.py's own docstring says t_{n-1}. sigma^2 uses n-1 not n-p. Prior/physics weight w_p = 1 is arbitrary, the rescaling n/(2 w_d sigma^2) is ad hoc, and w_p-dependence was shown in the old paper.
Fix: put marginal Laplace (with t-quantile) in the main table, conditional in a footnote; show the sensitivity to tau and w_p on the real windows; use an exact Gauss-Newton / autodiff Hessian rather than finite differences; explain why 250 negative eigenvalues do not invalidate the interval or admit that they do. Effort: 1 day.

**B5 [Major] Reference uncertainty is ignored and its source is partly unverified.**
Where: problem_*.py (LAM_REF_SD defined, never used in the windowed analysis); make_tables.py; windows.summarise.
Problem: the reference is an external, uncertain number. For windows its relative sd (0.0001 Co, 0.0006 Mn, 0.001 Sr, 0.0032 Tl) is negligible next to 0.3-5 % se, but for full records it is not (Tl full-record se / lambda = 0.095 % vs reference 0.32 %; Co-60 segmented se 0.05 % vs 0.014 %). Reference values: I verified by web search that the NIST SRM certificate, ENSDF (Browne and Tuli, NDS 114, 1849) and the DDEP table give Co-60 T1/2 = 1925.28 (14) d, while your code and protocol use 1925.23 (27) d and attribute it to "IAEA-CRP-XG"; I could not confirm 1925.23(27) in any source. The difference is tiny (0.003 %) but a wrong citation is the kind of thing a reviewer checks. For Tl-204 (3.783(12) y), Sr-90 (28.91(3) y) and Mn-54 (312.20(20) d) I did not verify the values or whether other evaluations (DDEP vs ENSDF) differ by more than the quoted sd; [U] from memory I believe the Sr-90 values differ between evaluations by more than 0.1 %, so check.
Fix: tabulate ref values from at least two evaluations per nuclide with citations; propagate sigma_ref (in quadrature in z; as a shift in coverage); include the inter-evaluation spread as sensitivity. Effort: 0.5 day.

**B6 [Major] Multiplicity and forking paths.**
Where: PROTOCOL Amendment 1; RESULTS.
Problem: protocol was amended after seeing spectra; ROI changed from [1100,1400) to [1000,1400); tracked vs fixed variants; Mn tracked added after the first Mn result was known; the day-71 segment was introduced after the full-record bias was seen; Co-60 phys_ranges fixed after the fact (per your note); L values chosen without justification. Co-60 result "+0.3 % after tracking plus a step" is exactly the sort of number that looks tuned (the single largest day-to-day change in the series is placed in the model as a level shift).
Fix: a forking-paths table listing every analyst choice, its date, whether it preceded the relevant outcome, and results under all reasonable alternatives (specification-curve style). Do not report the best variant as the headline. Effort: 1 day.

**B7 [Major] The windowed "seg" method is a data-adaptive extra parameter and is not symmetric across methods.**
Where: windows.py lines 50-54, segment_fit.py.
Problem: segmentation is applied to the classical Wald interval only; PINN methods do not get it. A step is added only if the event is >= 10 d inside the window (events within 10 d of the edge are ignored but still bias the fit). Event lists differ in provenance: Tl events are gap midpoints from the data (>1.5 d gaps), Sr is a hand-computed time, Mn has a metadata date plus a stored-calibration change at 182.548, Co has one stored-calibration change at 71.035. The Tl docstring in segment_fit.py names outages "Dec 27-29 2015, Jan 19-20 2016, Feb 1-17 2016" but the code finds Dec 27-29, Feb 1-17 and Mar 1-3 2016 (no gap > 1.5 d on Jan 19-20), so events.json contradicts its own documentation [V]. Wald with t_{n-S-1} after a step estimated from the same data under-covers by the usual post-selection logic.
Fix: either apply identical segmentation to all methods or drop seg from the table; document each event with its source (data descriptor line, file timestamp), and test the sensitivity to the 10-d rule. Effort: 0.5-1 day.

**B8 [Minor] Quantile and degrees-of-freedom choices.** Wald uses t_{n-2}; profile uses F_{1,n-2}; both are fine for iid but with r1 ~ 0.5-0.9 the effective n is 5-20 times smaller. Use n_eff = n (1-r)/(1+r) or the HAC-based df. Effort: 0.5 day, included in B1.

**B9 [Minor] rel_bias_pct is a mean of relative errors and is dominated by outlier windows** (Sr -101 %, Co tracked L = 60 window 1 with lambda-hat 0.1998, +52 %). Use the median and report all windows individually in a supplement. Effort: 0.5 h.

---

## C. Data and reduction issues

**C1 [Critical] Systematic effects are of the same order as, or far larger than, the statistical errors, and none is corrected.**
Where: all loaders; Amendment 1.
Problem: Tl-204 (GM, 145-179 cps): lambda-hat -6.2 % in every window and full record; a non-paralysable dead time of 385 us (a value I could not check against the tube's data sheet [U]) reproduces it exactly and is statistically indistinguishable from "no dead time and a biased lambda" because tau and lambda are collinear (r = 0.9996). Mn-54 NaI: net rate 3100 cps at day 0 falling to 970 cps; lambda-hat is +1.8 % too high after segmenting, the opposite sign to dead-time loss, which points to gain/threshold/ROI-edge loss or pile-up that scales differently; Co-60 +5 % after peak tracking. The step in the Tl-204 record of +8.3 % at the 1-17 Feb gap is a hardware event the analysis cannot explain. The log's "dead-time, background" sensitivity checks are post hoc and full-record only.
Fix: (i) an explicit measurement model per detector: A exp(-lambda t) / (1 + tau A exp(-lambda t)) + background B (+ gain-loss factor for NaI), with tau and B from independent information (data sheet; known source-free background periods; the deposit's own background files if present [U]); (ii) show the lambda-tau profile and say clearly that it is not identified from one source; (iii) a two-source or rate-ratio check using records measured on the same detector, if the deposit has them [U]. Effort: 3-5 days.

**C2 [Major] Dead time and live time are not accounted for in the NaI files.**
Where: nai_reduce.js (live column f[2]), problem_mn.py/problem_co.py (y = counts/live).
Problem [V]: in both NaI daily files live / n = 1800.0 exactly on every day (live time = nominal 1800 s per spectrum), so either the MCA preset is real time and "live" is not measured, or it is measured and always 1800; I cannot tell from the committed files [U]. If real time is preset, dead-time loss at 500-3000 cps is uncorrected; if live time is preset, then spectra count a fixed live time and the count rate (counts/live) is already corrected for MCA dead time but not for pile-up. Co-60 coincidence summing (1173 + 1332 summed peak at 2505 keV, outside your windows) also removes counts from the photopeaks in a rate-dependent way.
Fix: check the raw header/columns (real time, live time) in the browser reducer and report the dead-time fraction per day; apply a rate-dependent correction or quantify the bias bound. Effort: 1 day.

**C3 [Major] Gain tracking is multiplicative only, uses one line, and the amendment's own numbers show an offset.**
Where: nai_reduce.js lines 12-14, 35-45, 62-67; PROTOCOL Amendment 1.
Problem: the amendment reports Co lines at 1173/1328 keV (Dec 2014) and 1156/1316 keV (May 2016): the 1173 line moved -1.45 %, the 1332 line -0.9 to -1.2 %. A pure gain change would move both by the same fraction, so there is an additive offset or non-linearity that a one-line multiplicative rescale cannot remove. Centroid = centre of mass above half-height within +/-20 channels of the 5-channel maximum, which is biased by the Compton shelf under the line and by line-shape change; no uncertainty is propagated into the daily rate. Channels are assigned to the ROI only if their whole span lies inside it, creating a discrete (1.5-1.6 keV) edge quantisation that interacts with the continuous rescale. The Co-60 ROI [1000,1400) keV is mostly Compton continuum plus two photopeaks (net rate is 98.7 % of ROI), so it is not a "net peak area" and is sensitive to the low-energy threshold and to radon-progeny lines (Bi-214 at about 1120 keV [U, from general knowledge]) that vary seasonally. Mn-54 sidebands [640,750) and [920,1030) keV for a 835 keV line: the lower one sits just above the Compton edge (about 639 keV) of the 835 keV line, so the sideband contains source signal and the 170/220 scaling subtracts part of it.
Fix: two-line tracking (or linear gain + offset) for Co-60; fit the peak area with a Gaussian + linear background per spectrum instead of fixed ROI sums; propagate centroid uncertainty; show the sensitivity to ROI edges (+/-20 keV) and to the half-height rule as a specification curve. Effort: 2-3 days (needs the raw files in a browser).

**C4 [Major] Day-selection rules are inconsistent across records and contradict the protocol sentence "no day is removed by the analyst".**
Where: problem_sr.py load (min_n=36); problem_d.py load (no rule); nai_reduce.js finish (drop day with any NaN); PROTOCOL.
Problem [V]: Sr-90 drops 2 days (n = 2 and 13; threshold 36 is not justified or tested, though the protocol calls the day rules "published"); Tl-204 keeps 22 days with 27-59 intervals out of 72 (partial days sample a different time of day, important if temperature or mains drives the rate) and 1 day each with 27, 29, 33, 34, 35 intervals; Mn-54 drops day 336 (2 empty cells), Co-60 drops nothing. Sr-90 days with n = 60 and 71 are kept, and the mean of "counts per interval" weights them equally with n = 72 days.
Fix: one rule across records, stated before looking (e.g. n >= 0.8 n_max), with the effect on lambda-hat of every threshold (sensitivity); weight by n or fit counts directly (Poisson/NB GLM with offset log n). Effort: 0.5 day.

**C5 [Major] Poisson vs overdispersion and weighting are not modelled.** Daily mean y has Poisson sd of 0.02-0.3 % but residual sd of 0.1-3 % (chi2/dof 5-230). A GLM with a random daily/weekly level (or quasi-likelihood with estimated dispersion and HAC) is the standard approach. The OLS with constant variance gives zero weight to the heteroscedasticity due to partial days. Effort: 1 day (part of B1).

**C6 [Major] Environmental covariates and C-14 not done (protocol promised them).** The deposit contains room temperature, humidity, pressure files (per protocol) [U]; none was used. A reviewer will say that drift must be modelled with the covariates before any coverage claim, and that "explanations of any miss are tested only with real covariates" is vacuous if the test is never done. Fix: add covariates as regressors or as a baseline model (baseline = linear in T, P, RH + slow spline), compare lambda-hat. Effort: 2 days.

**C7 [Minor] Background subtraction.** No background-run subtraction in GM records (a constant B biases lambda by -B/rate; your classical_real.py varies B but only for the full Tl record); for NaI the sideband k (170/220, 400/300) is a width ratio assuming a flat continuum, which is wrong for a falling background. Effort: 1 day.

**C8 [Minor] Time stamps.** Clock times are read as written (no time zone, no DST); the `mean_time` of a day is the mean of the spectrum stop times; Tl uses epoch-day grouping, Sr and NaI use 24-h blocks from the first record, so day boundaries differ between records and windows are anchored on the mean time of the first day. Harmless for lambda but should be stated. Effort: 1 h.

---

## D. Code and reproducibility issues found by reading and running the code

**D1 [Critical] Pre-registration timing cannot be demonstrated.**
Where: git history; PROTOCOL header ("fixed 17 Dec 2026, before the Co-60 reduction, any window analysis or any new estimate was looked at") and Amendment 1.
Problem [V]: commit a4e4eb5 (17 Dec 2026 14:16 +0530, "WIP, not pushed") contains the protocol, the Co-60 daily files, nai_reduce.js, the windows code and all results in one commit; no earlier commit holds the protocol; the repo branch is local. A reviewer cannot confirm the order of events. The log also records that the protocol was fixed after the Mn-54 and Tl/Sr results already existed in the earlier manuscript (which all missed), so the real-data hypothesis was not independent of earlier looks.
Fix: do not use the words "pre-registered" or "fixed before" unless an external timestamp exists (OSF, git tag pushed to a remote, Zenodo); describe the protocol as "specified after exploratory analysis of the first three records". Effort: 0.5 day.

**D2 [Critical] Raw-to-daily steps are not reproducible from the repository.**
Where: README_revision.md items 5-7; nai/nai_reduce.js; gm_daily.js; mn54/make_daily_mn54.py.
Problem: no raw file is on disk; the NaI reductions (Co-60 tracked and fixed, Mn-54 tracked) were run in a browser and only hashes were checked [per your log; I cannot verify]; the Python Mn reduction was tested only on a synthetic file; gm_daily.js exists but nothing records that its output equals the committed daily_raw.txt / daily_sr90.txt (README still says there is no script); the Co-60 and tracked-Mn daily files have no recorded output hash in the repo; RESULTS_real_only.md has no script that generates it (windows.py writes windows.json and window_pinn.py the per-window JSONs; make_tables.py only handles tl204|sr90|mn54 full-record tables; the table is hand-assembled [V by grep: nothing references RESULTS_real_only]); there is no full-record classical or PINN script for Co-60 and no co60 JSON, though the protocol says every full record is reported as before; segment_fit.py has no Co-60 branch although Co-60 events exist.
Fix: a single `make_all.sh` with downloads (by URL and SHA-256) -> daily files -> windows -> tables, run on a clean clone, and a hashes.txt for every committed daily file; add co60/classical_co.py, co_pinn.py; a script to build RESULTS. Effort: 2-3 days.

**D3 [Major] Inconsistent conventions between files.**
* YEAR = 365.25 for Tl/Sr/Mn and 365.24219878 for Co; the Mn reference is converted with 365.25 and the Co one with 365.2422 (consistent within a record, but different records then have different time units; fine, but say so).
* Time-origin conventions differ (Tl: epoch days with T0_DAY = 16523; others days from first record); events.json is therefore in different frames per record and has no metadata.
* classical_fit lambda search bounds differ: Tl (1e-4, 3.0) excludes negative lambda, Sr/Mn/Co (-0.3, 3 or 5) allow it; bounded Brent assumes unimodal SSE(lambda), unchecked for 60-d windows with lambda-hat near zero.
* phys_ranges are per-record hard-coded (Tl (0.05,0.5), Sr (0.005,0.1), Mn (0.3,1.5), Co (0.03,0.5)); in a PINN with unbounded L-BFGS these only set the initialisation (verified: Sr windows with lambda-hat = -0.068 and 0.0038 were reached), but they decide the spread of "deep ensemble" members and so any claim about ensemble width ("set by the initialisation range", as the old paper says) is not tested here; and per your note the Co range was changed after the fact.
* Full-record PINN scripts normalise y by the single first day (`Y0 = y[0]`, e.g. mn_pinn.py), windows use the mean of the first three days (window_pinn.py line 107); neither is justified, lambda is scale-free in principle but the PINN's fixed init range c in (0.9,1.1) matters for convergence: a noisy first day shifts the normalised amplitude by up to 1-3 %. Fix by normalising with the LS amplitude.
* windows.py keeps the last, shorter window if it has >= 0.8 L days, so windows in one cell have different lengths (48-60 days at L = 60).
* The PINN column in RESULTS is evaluated on the same window selection but with normalised y, the classical with raw y: equal lambda, but the se_cond is from a different rescale.
Effort: 1 day.

**D4 [Major] Random seeds.** window_pinn.py seeds with SeedSequence([20261219, 7, w, L]) (no record id), so every record gets the same random streams for the same (w, L); results across records are correlated at the init level. 20261219 is a date in the future relative to the run (cosmetic but odd). A single run per window; no repeat of the whole 9-fit ensemble with another seed to show the width is optimiser noise. Effort: 0.5 day.

**D5 [Major] Training/convergence is not reported.** No loss values, gradient norms, or flags per window are saved; Adam 2000 + L-BFGS 2000 with ftol = 1e-15, gtol = 1e-11 and maxiter = 2000: a failed or early-stopped optimisation would produce the same collapse. At least save `success`, `nit`, final loss, physics and data residual RMS per window (the full-record scripts store data_rms_rel and phys_rms; the window script does not). Effort: 0.5 day.

**D6 [Minor] events.json has no provenance and is a bare list.** Add keys: record, date/time, source (descriptor, gap, calibration change), reference frame. The Mn event at 153.87 d is described as a metadata date in segment_fit.py; 182.548 is from the stored-slope change; the Co-60 file has the first stored-slope change at 71.035 but not the 3 May 2015 flat-top change that applies to the Mn-54 record [U whether it applies to the Co-60 acquisition]. Effort: 1 h.

**D7 [Minor] requirements.txt lists numpy, scipy, pandas, matplotlib but the PINN uses a custom NumPy autodiff (common/ad.py) and node is needed for reductions; pycache shows Python 3.13 while README says 3.10+; no versions pinned.** Effort: 0.5 h.

**D8 [Minor] windows.summarise returns z_sd = None for single windows and RESULTS prints "None"; z mean/sd on 2-9 windows is not interpretable.** Report per-window z values.

---

## E. Claims in the old manuscript that must be deleted or reframed

Source: /tmp/paper/clean.txt (the synthetic-based paper) and the project's editor-comments log.
1. Title/abstract/RQs: "frequentist coverage ... on three synthetic problems with known truth", "classical estimator was calibrated in every identifiable setting" - **delete**. On real data the classical Wald/profile miss in 71 of 81 windows and in every full record; the sentence cannot appear in a real-only paper and the classical interval is not "the reference against which PINN intervals should be checked".
2. "Classical ... 4-150 times cheaper" and Fig. 7 / Table on cost - **delete** (rests on Problems A and C); a single cost sentence (about 12 s per window for 9 PINN fits vs milliseconds) may stay as a measured fact.
3. Problem B non-identifiability (a + b only), Problem C heat equation, Problem A multiple branches - **delete entirely** (synthetic). The "non-identifiable rates / initialisation range sets the ensemble width" mechanism cannot be shown on real data; can only be mentioned as prior literature or as a limitation.
4. Practitioner checklist (6 items, Table 13) and "an interval that fails checks 1-5 should not be reported" - **delete or reframe as untested**; it was derived and tested on the same synthetic problems (the old manuscript says so).
5. Spearman 0.95 width-vs-coverage over 23 cells, interval-score tables, "41 of 41 misfit rule", effective degrees-of-freedom / noise-fitting analysis (Section 5.4, 6.1) - **delete** (synthetic).
6. Marginal Laplace "calibrated on Problem A with continuation", cutoff-tau curves (Fig. 6) - **delete**; the real-window analysis shows marginal Laplace = Wald with n_neg ~ 250, which is a different statement.
7. Section 5.12 claims ("all 30 PINN and classical intervals miss the reference", "Sr-90 is a weak test by design") - **reframe**: the misses are measurement-chain effects plus unmodelled serial correlation; no PINN-specific conclusion.
8. Any sentence suggesting the real data "validate" or "confirm" the synthetic conclusions - **delete**. Deep-ensemble collapse is the only mechanism both studies share, and it is now shown to follow from optimiser tolerance on a convex-like problem.
9. The related-work gap claim ("what is missing is a side-by-side measurement ... on purpose-built problems where the truth is known") - **delete**, because the new study does not have a known truth.
10. Limitations/external validity: must now state that real-data truth is external, that the PINN reduces to LS, and that windows are dependent. The old "Statistical validity" paragraph (R = 50-100 replicates) no longer applies.
11. Contributions list item 1 ("replicate-based coverage study of eight PINN constructions") must become something like "a documented failure analysis of interval constructions on four real decay records".
Also: with no synthetic data the paper has no setting in which any method *can* be shown calibrated, so no positive recommendation can be made. The paper can only be a negative/diagnostic result and should be sized accordingly (short communication, or a section inside a measurement paper), not a Q2 full paper claiming a benchmark.

---

## F. Missing analyses and literature a reviewer will demand

Analyses:
1. Decay-physics baseline: lambda from a model with a free background and measured dead time (C1), with covariates (C6).
2. Honest error model: HAC / GLS-AR(1) / block bootstrap / quasi-Poisson intervals for each window and for the full record (B1).
3. Excess-variance / random-effects analysis across windows (tau^2 in a meta-analytic model), Birge ratio, and funnel/z-plot per record.
4. A no-decay control (C-14 and possibly a long-lived-source file), and a pre-decay "placebo" fit with a fake time axis (permute window order or fit lambda on stationary segments) to show the false-positive rate of "decay detected".
5. Proper-scoring comparison (Winkler interval score, width) and sensitivity to nominal level (68/90/95 %).
6. Power/detectability table: smallest bias detectable in each window with the HAC se.
7. Independent real records: other nuclides in the deposit [U which], or other public decay data (long GM or HPGe series with documented half-life). Four detectors are not a sample.
8. PINN side: an ensemble with data resampling (done: pairs), a deep ensemble with different init distributions (to show the collapse is optimiser-driven), a Bayesian/HMC or conformal reference (the project's own plan names B-PINN, conformalised PINNs).
9. Sensitivity of everything to window start (shifted grids), since windows are anchored at the first day.

Literature a reviewer will expect (all are to be checked by you before citing; I did not verify bibliographic details except where stated):
* Decay-rate variation controversy and null results on the same kind of data: Jenkins and Fischbach (claims of annual modulation), Norman et al., Cooper (Cassini RTG), Bellotti et al. (Gran Sasso), Pomme et al. (long-term decay-rate measurements and metrology reviews), Kossert and Nahle; the Goddard et al. descriptor itself. If the dataset was built for such tests, say so and cite the corresponding analyses.
* Dead time and counting statistics: Knoll, Radiation Detection and Measurement; Muller on dead-time corrections; Pomme on uncertainty of counting.
* Nuclear data evaluations: ENSDF (NDS), DDEP monographs (BIPM Monographie 5), IAEA X-ray and gamma-ray standards. Use the evaluators' own citations; I confirmed Co-60 1925.28(14) d in the NIST SRM certificate and ENSDF (60Ni page), not 1925.23(27).
* Uncertainty framework: JCGM 100 (GUM) and JCGM 101; Birge ratio / Rajeval-style consistency; Bates and Watts, Seber and Wild (nonlinear regression, curvature and profile intervals).
* Dependent-error inference: Newey and West; Andrews; Kunsch (block bootstrap); Politis and Romano (stationary bootstrap); quasi-likelihood (McCullagh and Nelder).
* PINN UQ: Yang, Meng, Karniadakis (B-PINNs); Psaros et al. (UQ in scientific ML, already cited); Lakshminarayanan et al. (deep ensembles), Fort et al.; Ritter et al., Daxberger et al. (Laplace redux); Pilar et al.; Zou et al. and the NeuralUQ library (already named in the log); conformalised PINNs (Podina et al., already in the log).
* Coverage under misspecification: White (1982, quasi-ML), Kleijn and van der Vaart (Bernstein-von Mises under misspecification). This is the theory that says what an interval covers when the model is wrong.

---

## G. Must be done before rewriting the manuscript (priority order)

1. Decide the claim: with these data the paper can only say "intervals built under an iid error model miss by many standard errors; the PINN variants reduce to LS or to degenerate intervals". Write that sentence first and make the title/abstract match (A1, A2, B2, E). [0.5 day]
2. Fix provenance: push the repo/tag, add hashes for every daily file, add scripts for Tl/Sr daily (verify gm_daily.js against the committed files), Co-60 full-record classical/PINN/segment, and a script producing RESULTS; drop the words "pre-registered/fixed before" (D1, D2). [2-3 days]
3. Add the dependence-aware comparators (HAC, GLS-AR(1), block bootstrap) to windows and full records, and the z / excess-variance endpoint (B1, A1). [2-3 days]
4. Dead-time / background / pile-up measurement model with the lambda-tau identifiability profile; check live-time columns in the raw spectra (C1, C2). [3-5 days; needs browser access to the raw files]
5. Rebuild the PINN columns properly: marginal Laplace with t quantile as the main one, pairs bootstrap with B >= 200, centred on the point estimate and block-resampled, convergence diagnostics saved, record-specific seeds (B3, B4, D4, D5). [2 days compute]
6. Day-selection harmonisation and sensitivity (C4) and the event table with provenance (B7, D6). [1 day]
7. C-14 null control and the environmental covariates (A4, C6). [3 days]
8. Peak-tracking upgrade (two-line or gain+offset, Gaussian + background area) and ROI specification curve (C3). [2-3 days]
9. Propagate reference uncertainty and correct the Co-60 reference citation; two evaluations per nuclide (B5). [0.5 day]
10. Forking-paths table and a primary/secondary endpoint list (A5, B6). [1 day]
11. Only then rewrite: remove all items in E, shrink the paper to what is supported, and add the missing literature in F. [1 week]

Total realistic effort before a defensible rewrite: about 3-4 weeks of full-time work, dominated by items 3-4 and 7-8. If time is short, items 1, 2, 3, 5, 9 are the minimum for an honest short note.

---

## Appendix: facts I could not verify
* Raw-file contents (live vs real time, header metadata, covariate files, other nuclides in the deposit): raw files not on disk.
* 1925.23(27) d for Co-60 (found only 1925.28(14) d in NIST/ENSDF); other reference values and inter-evaluation spreads.
* Whether the 3 May 2015 flat-top change applies to the Co-60 acquisition; the real tube data sheet for the Tl-204/Sr-90 GM counters (dead time).
* That the NaI reductions were actually run on the full raw files and their hashes (stated in the project log, not reproducible here).
* All literature names above except Co-60 half-life sources are from memory; check titles, years and DOIs before citing.
