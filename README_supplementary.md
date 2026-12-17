# Supplementary code: interval constructions for a decay constant on real counting records

Companion code for the paper "Interval constructions for a radioactive decay constant on real counting records".
Only real data are used (Goddard et al. 2020, Data in Brief 31, 105828, DOI 10.1016/j.dib.2020.105828; Mendeley Data DOI 10.17632/tfcc3jk869.1, CC BY 4.0). No simulated data.

## Quick start
```
python -m venv venv && source venv/bin/activate        # Windows: venv\Scripts\activate
pip install -r requirements.txt
python run_all.py            # about 1 minute
python run_all.py --pinn     # also regenerates all 60-day PINN windows (about 30 minutes, 2 cores)
```
Tested with Python 3.13, numpy 2.5, scipy 1.18, pandas 3.0, matplotlib 3.11, nbconvert 7.18 on Linux, 2 CPU cores, no GPU.
No GPU, PyTorch or internet access is needed: the PINN uses a small NumPy network (`real_data/common/net.py`).

## What run_all.py does
1. Checks the SHA-256 hashes of the shipped files against `real_data/MANIFEST.json`.
2. Reruns every analysis script in a scratch copy and compares each result file with the shipped one (relative tolerance 1e-6).
3. Retrains window 0 of the Co-60 peak-area series from scratch (or, with `--pinn`, all 8 records) and compares point estimate, ensemble mean, bootstrap interval and Laplace standard error with a 2% tolerance (network training depends slightly on the BLAS build).
4. Executes the notebook `real_data/real_only_analysis.ipynb` (12 sections) and checks that no cell raises an error.
The script exits with status 0 only if everything passes. The shipped files are never overwritten.

## Layout (`real_data/`)
| Path | Role |
|---|---|
| `tl204/daily_raw.txt`, `sr90/daily_sr90.txt` | daily Geiger-Mueller tables (raw-to-daily check in MANIFEST.json) |
| `co60/daily_co60_*.txt`, `mn54/daily_mn54*.txt` | daily NaI tables: ROI fixed, ROI tracked, Gaussian peak area |
| `c14/daily_c14.txt`, `env/daily_env.txt` | C-14 control and environmental logger |
| `refs.json`, `events.json` | reference decay constants (LNHB/DDEP) and documented events |
| `windows.py`, `windows2.py` | windows, OLS, Newey-West, GLS, block bootstrap, Cochran Q |
| `segment_fit.py`, `segment_peak.py` | level-step fits (ROI and peak-area series) |
| `c14_env_analysis.py`, `nai_peakfit_analysis.py`, `deadtime_profile.py`, `kappa_whatif.py`, `harmonised_days.py` | control, peak-area, dead-time and day-rule analyses |
| `window_pinn2.py`, `pinn_peak_compare.py`, `common/` | PINN, deep ensemble, bootstrap, Laplace |
| `nai/*.js`, `gm_daily.js`, `mn54/make_daily_mn54.*` | raw-to-daily reductions (run in a browser; the raw files are not included) |
| `RESULTS*.md`, `*.json`, `fig_*.png` | shipped results used for the comparison |
| `PROTOCOL_real_only.md`, `README_real_only.md` | design, amendments, known gaps |

## Provenance and limits
- The raw Mendeley files (about 160 MB for the NaI spectra) are not included. The daily tables are, with hashes. `nai/nai_peakfit.js` and `gm_daily.js` document how they were made; those scripts were run in a browser and are not exercised by `run_all.py`.
- The Co-60 offset and the Mn-54 sign dependence are unresolved (see the paper, Sections 4.4 and 6).
- The analysis was prepared with AI assistance and has not been independently reviewed.
