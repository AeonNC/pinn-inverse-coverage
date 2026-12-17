# Real-data-only protocol (fixed 17 Dec 2026, before the Co-60 reduction, any window analysis or any new estimate was looked at)

All results come from the public Goddard et al. (2020) records (Data in Brief 31, 105828; Mendeley Data DOI 10.17632/tfcc3jk869.1, CC BY 4.0).
No simulated data are used anywhere in the analysis. Unit tests of code (a tiny hand-made input) are not results.

## Records and independent reference values (lambda_ref, per year)
| record | detector | reduction | reference half-life |
|---|---|---|---|
| Tl-204 | GM, counts / 20 min | daily mean (existing) | as in problem_d.py |
| Sr-90 | GM, counts / 20 min | daily mean, days with >= 36 intervals (existing) | as in problem_sr.py |
| Mn-54 | NaI spectra | ROI [750,920) keV minus 170/220 x sidebands (existing) | 312.20(20) d (ENSDF) |
| Co-60 | NaI spectra | ROI [1100,1400) keV minus 1.0 x sideband [1400,1700) keV (NEW, fixed here) | 1925.23(27) d (IAEA-CRP-XG, 1 y = 365.24219878 d) |
| C-14 | liquid scintillation, counts / 30 min | daily mean of total counts (NEW) | 5700 y class, lambda_ref ~ 1.2e-4 /y: a null control (no visible decay in 2 y) |

Co-60 windows were fixed from the known gamma energies (1173.2, 1332.5 keV) and a look at the summed first 54 spectra (lines at 1171 and 1328 keV;
almost nothing above 1400 keV). Sensitivity reported afterwards: k = 0 (no sideband).

## Primary question
Does a 95% interval for the decay constant contain the independent reference value, in real data, as a function of the length of data used?

## Design (windowed coverage)
* Cut each record into NON-overlapping windows of L days, L in {60, 120, 180}, starting at the first day; a window is used when it holds at least 0.8 L daily values;
  nothing is dropped inside a window and no day is removed by the analyst (the published day rules of each record apply unchanged).
* In every window fit y = A exp(-lambda t) and form: classical Wald (t_{n-2}) and classical profile-F intervals; PINN deep ensemble (8), PINN pairs bootstrap (8),
  PINN marginal Laplace (existing settings of the *_pinn.py scripts, applied to L = 60 and 120 only if compute allows; the classical methods use all L).
* Endpoints per (method, L): coverage of lambda_ref with Wilson 95% interval; mean and sd of z = (lambda_hat - lambda_ref)/se; median interval width.
* Windows inside a record share one detector, so they are not independent: report the number of windows AND the number of records, and treat pooled coverage as descriptive.
* Each full record is also reported as before (one interval each), plus the level-step analysis at documented outages (segment_fit.py).
* Explanations of any miss are tested only with real covariates in the same deposit (room temperature, humidity, pressure; envirodata file) and reported as post hoc.

## What is not claimed
No calibration claim for the PINN methods in general; only what these windows show. Reference values are external, not exact truth: a miss can come from the method
or from the measurement chain (dead time, background, detector drift), and the real data cannot separate the two.

## Amendment 1 (17 Dec 2026, made after seeing spectra but BEFORE any Co-60 decay fit)
Looking at the raw Co-60 spectra (calibration check only) showed that the stored energy calibration does not follow the detector gain: the 1173/1332 keV lines
sit at 1173/1328 keV in Dec 2014 and at 1156/1316 keV in May 2016 on the stored scale (about -1.5 %); the stored slope itself changed once (1.5366 -> 1.5832 keV/ch, day 70).
Fixed energy windows then lose Compton continuum and peak counts at their edges as the lines move, which would fake a decline. Therefore:
* Primary reduction for the NaI records = peak-tracked (nai/nai_reduce.js --mode track): the 1332.492 keV (Co-60) / 834.848 keV (Mn-54) line is located in every spectrum and
  the energy scale is rescaled by line/centroid before the windows are applied. Co-60 windows: ROI [1000,1400) keV, sideband [1400,1700) keV, k = 400/300 (width ratio); k = 0 and the
  fixed-scale reduction are reported as sensitivity. (The earlier planned ROI [1100,1400) sat on the Compton edge of the 1332 keV line, which moves with the gain; it was never used.)
* Mn-54: the file used in the first manuscript version is the fixed-scale reduction. The tracked Mn-54 reduction is added as a post hoc sensitivity analysis (it was decided after the
  first Mn-54 result existed) and both are reported.
* A new level (segment) is allowed whenever the stored calibration changes or a documented event (power outage, setting change) occurs. Segment boundaries come from file metadata and
  the data descriptor, never from the count rate.

## Amendment 2 (17 Dec 2026, after the first-pass results were known)
Three checks were added after an editor-style review. All are post hoc and none was registered with an outside body.
* Raw-to-daily check for Tl-204 and Sr-90 (hashes in MANIFEST.json).
* C-14 no-decay control and environmental regressions (c14_env_analysis.py). Windows and HAC rules as in the main analysis; the high-pass is a 30-day running median chosen by me.
* Peak-area reduction of the NaI spectra (Gaussian line(s) + quadratic background, Neyman weights, three channel windows) replacing nothing: it is reported next to the ROI reductions.
  Dead time: LiveTime/RealTime/DeadTime are recorded per spectrum, so the rate is counts per live second; the rate without live-time correction is reported as a sensitivity.
  The main window of each line (Co-60 ch 690-960, Mn-54 ch 470-650) was chosen after test fits on the first day's summed spectrum only and before the full set was fitted; the other two windows were fixed at the same time and form the specification curve. Mn-54 day 336 had non-finite channels in the sum, handled as noted in nai/nai_peakfit.js.

## Amendment 3 (17 Dec 2026, after the second-pass results were known)
Five open items were worked, all post hoc: level-step fits redone on the peak-area series (segment_peak.py; steps kept only where the rate or line position shows one), PINN 60-day windows run on the peak-area series (window_pinn2.py co60_peak / mn54_peak, pinn_peak_compare.py), a what-if with an extra loss proportional to the MCA dead fraction (kappa_whatif.py), and one day-selection rule for all records as a sensitivity analysis (harmonised_days.py: keep days with at least 75% of the nominal intervals, 72 x 20 min for the GM tubes and 48 x 30 min for the NaI spectra). The main analysis keeps each record's own rule. No synthetic data were used.
