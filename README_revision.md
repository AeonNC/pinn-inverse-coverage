# Revision additions

* `src/run_bc.py`: replicate count is now set with the environment variable `RREP` (default 50). Seeds come from `SeedSequence([SEED, cell_id, rep])`, so extra replicates are independent of the first 50. Example: `RREP=200 python3 src/run_bc.py B8`.
* `real_data/`: Problem D. Three real decay records from Goddard et al., Data in Brief 31 (2020) 105828, Mendeley Data DOI 10.17632/tfcc3jk869.1 (CC BY 4.0).
  * `tl204/` Tl-204 Geiger-Muller counts, reference T1/2 = 3.783(12) y (Chiara and Kondev, NDS 111, 141, 2010).
  * `sr90/` Sr-90 Geiger-Muller counts, reference T1/2 = 28.91(3) y (Basu and McCutchan, NDS 165, 1, 2020).
  * `mn54/` Mn-54 NaI spectra reduced to a net 835-keV rate (ROI 750-920 keV, sidebands 640-750 and 920-1030 keV) by `make_daily_mn54.py`, reference T1/2 = 312.20(20) d (Yang and Huo, NDS 121, 1, 2014).
  * Each folder has `problem_*.py` (data loader and constants), `classical_*.py`, `*_pinn.py` and the result JSON files; the `daily_*` files are the daily aggregates actually fitted.
  * The shared `ad.py`, `net.py` and `laplace.py` are in `real_data/common/`; every script finds them and its data relative to its own location.
* `torch_check/`: independent PyTorch re-implementation of Problem A (only four datasets finished).
* `src_extra/`: the Problem C classical audit (`probc_check.py`, `c_big.py`), the Problem B initialisation-range test (`b_range.py`) and the extended-coverage summaries (`an_ext.py`, `ext2.py`).

## Order of execution
All paths are relative to the repository, so every script can be run from any working directory after a fresh clone (Python 3.10+, `requirements.txt`; `node` only for the optional JavaScript check in step 5).

1. Original study (see `README.md`): `src/run_*.py` in the order listed there, then `make_paper_assets.py`, `journal_assets.py`, `journal_tables.py`.
2. Extended Problem B: `cd src && RREP=200 python3 run_bc.py B8 && RREP=200 python3 run_bc.py B32` (resumable), then the scripts in `src_extra/` (`an_ext.py`, `ext2.py`; they now take the result folders from the repository layout).
3. Problem C classical audit and Problem B initialisation-range test: `src_extra/probc_check.py`, `src_extra/c_big.py`, `src_extra/b_range.py`.
4. Problem D, one record at a time (`tl204`, `sr90`, `mn54`), each in about a minute on 2 cores:
   `python real_data/<rec>/classical_<x>.py` (classical fits, block bootstrap, half-sample fits), `python real_data/<rec>/<x>_pinn.py` (ten PINN constructions), `python real_data/make_tables.py <rec>` (interval tables), then `python real_data/tl204/make_real_assets.py` (Fig. 8) and `python real_data/mn54/fig2.py` (Fig. 9). Here `<x>` is `real`/`sr`/`mn`. The committed `*_table.json`, `classical_*.json` and `*_pinn.json` files are what the manuscript tables were built from; re-running regenerates them (the `sec` timing fields differ).
5. Raw spectra to `daily_mn54.txt` (Mn-54 only):
   * download `NaI_Mn-54_30Nov2014to1May2016.csv` (161,713,458 bytes, SHA-256 `7859032219a90d33dea3cd92af097cf3ba789dfa58af5f8c7ff3bd47c1e70aed`) from Mendeley Data, DOI 10.17632/tfcc3jk869.1 (CC BY 4.0);
   * `python real_data/mn54/make_daily_mn54.py NaI_Mn-54_30Nov2014to1May2016.csv --check` writes nothing and prints whether the result is identical to the committed `daily_mn54.txt` (add `--out new.txt` to keep it);
   * `python real_data/mn54/test_make_daily_mn54.py` is a small self-test on a synthetic file; `node real_data/mn54/make_daily_mn54.js <csv>` is the same reduction in JavaScript.
   The reduction uses, for every spectrum, the energy span of each channel from that spectrum's own Slope and Offset (the gain changed twice, on day 182 and near day 365): a channel counts toward the 835-keV window [750, 920) keV or the sidebands [640, 750) and [920, 1030) keV when its whole span lies inside the window. Days are 24-h blocks from the first spectrum; day 336 is dropped because two sideband counts are empty. Day 0 sums (ROI 264,794,952; sidebands 25,153,469) and all 517 records are reproduced exactly.
6. Raw Geiger-Muller files to `daily_raw.txt` (Tl-204, `GM_Tl-204_29Mar2015to27June2016.csv`, SHA-256 `66d371779b35b311b2d10eb66be70977e93e31bf12ba7c050d060c4833175d1c`) and `daily_sr90.txt` (Sr-90, `GM_Sr-90_29Mar2015to7Jan2016.csv`, SHA-256 `3c724b2f14024b391343c6efb29c7d1098118cbb8fbf3b3bef171c3b8c4171fa`): the daily aggregates were made in a browser session and **there is no script for this step in the repository yet**; the daily files are committed and every later step starts from them.
7. The Word manuscript was assembled by hand-written scripts that are not in this repository.

Not re-run from a fresh clone: `src_extra/c_big.py`, `src_extra/b_range.py` and `torch_check/pt_A.py` (hours of compute); only their paths were changed.
