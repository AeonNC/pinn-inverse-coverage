# Revision additions

* `src/run_bc.py`: replicate count is now set with the environment variable `RREP` (default 50). Seeds come from `SeedSequence([SEED, cell_id, rep])`, so extra replicates are independent of the first 50. Example: `RREP=200 python3 src/run_bc.py B8`.
* `real_data/`: Problem D. Three real decay records from Goddard et al., Data in Brief 31 (2020) 105828, Mendeley Data DOI 10.17632/tfcc3jk869.1 (CC BY 4.0).
  * `tl204/` Tl-204 Geiger-Muller counts, reference T1/2 = 3.783(12) y (Chiara and Kondev, NDS 111, 141, 2010).
  * `sr90/` Sr-90 Geiger-Muller counts, reference T1/2 = 28.91(3) y (Basu and McCutchan, NDS 165, 1, 2020).
  * `mn54/` Mn-54 NaI spectra reduced to a net 835-keV rate (ROI 750-920 keV, sidebands 640-750 and 920-1030 keV), reference T1/2 = 312.20(20) d (Yang and Huo, NDS 121, 1, 2014).
  * Each folder has `problem_*.py` (data loader and constants), `classical_*.py`, `*_pinn.py` and the result JSON files; the `daily_*` files are the daily aggregates actually fitted. The Mn-54 daily file was produced by aggregating the raw spectra file in a browser session; the raw 161.7 MB file is not included, download it from the Mendeley record.
  * Scripts expect `ad.py`, `net.py` and `laplace.py` from `real_data/common/` on the path and use absolute `/tmp/work/...` paths that must be edited.
* `torch_check/`: independent PyTorch re-implementation of Problem A (only four datasets finished).
* `src_extra/`: the Problem C classical audit (`probc_check.py`, `c_big.py`), the Problem B initialisation-range test (`b_range.py`) and the extended-coverage summaries (`an_ext.py`, `ext2.py`).
