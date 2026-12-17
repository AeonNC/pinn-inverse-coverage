"""Build the Table 13/14 interval tables of Problem D from the saved classical and PINN fits.
Usage: python make_tables.py tl204|sr90|mn54   (writes real_table.json / sr_table.json / mn_table.json next to the data)
Reads classical_*.json and *_pinn.json of the same record; no fitting is done here."""
import sys, json
from pathlib import Path
HERE = Path(__file__).resolve().parent
rec = sys.argv[1]
cfg = {'tl204': ('classical_real.json', 'real_pinn.json', 'real_table.json', 'problem_d'),
       'sr90':  ('classical_sr.json',   'sr_pinn.json',   'sr_table.json',   'problem_sr'),
       'mn54':  ('classical_mn.json',   'mn_pinn.json',   'mn_table.json',   'problem_mn')}[rec]
sys.path[:0] = [str(HERE / rec), str(HERE / 'common')]
import importlib; pdm = importlib.import_module(cfg[3])
C = json.load(open(HERE / rec / cfg[0])); P = json.load(open(HERE / rec / cfg[1]))
lr, ls = pdm.LAM_REF, pdm.LAM_REF_SD; Z = 1.96; rows = []
def add(name, lam, lo, hi): rows.append((name, lam, lo, hi, hi - lo, bool(lo <= lr <= hi)))
add("Classical Wald (sigma from residuals)", C['lam'], *C['wald'])
add("Classical profile", C['lam'], *C['profile'])
add("Classical Wald, strict Poisson variance", C['lam'], C['lam'] - Z * C['se_pois'], C['lam'] + Z * C['se_pois'])
add("Moving-block bootstrap, 14-day blocks", C['lam'], *C['block']['14'])
add("Deep ensemble (M = 8)", P['deep8']['interval'][0], *P['deep8']['interval'][1:])
add("Pairs bootstrap (M = 8)", P['pairs8']['interval'][0], *P['pairs8']['interval'][1:])
l1 = P['lap_wp1']; add("Laplace marginal, w_p = 1", l1['lam'], l1['lam'] - Z * l1['se_marg_1e-08'], l1['lam'] + Z * l1['se_marg_1e-08'])
add("Laplace conditional, w_p = 1", l1['lam'], l1['lam'] - Z * l1['se_cond'], l1['lam'] + Z * l1['se_cond'])
lc = P['lap_cont']; add("Cont. + Laplace cond.", lc['lam'], lc['lam'] - Z * lc['se_cond'], lc['lam'] + Z * lc['se_cond'])
add("Cont. + Laplace marg.", lc['lam'], lc['lam'] - Z * lc['se_marg_1e-08'], lc['lam'] + Z * lc['se_marg_1e-08'])
out = dict(rows=rows, lam_ref=lr, lam_ref_sd=ls)
if rec == 'tl204': out['point'] = P['point']['lam']   # kept for the Tl-204 table as originally written
json.dump(out, open(HERE / rec / cfg[2], 'w'), indent=1)
for r in rows: print("%-42s lam=%.5f (%.5f, %.5f) ref inside=%s" % (r[0], r[1], r[2], r[3], r[5]))
