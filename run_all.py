"""Run the whole real-data analysis and check it against the shipped results.

    python run_all.py            # about 1-2 minutes: manifest hashes, every analysis script, one PINN window, notebook
    python run_all.py --pinn     # additionally regenerates ALL 60-day PINN windows (about 30 min on 2 cores)

Everything runs in a scratch copy of real_data/, so the shipped files are never overwritten.
Each regenerated JSON file is compared number by number with the shipped one (relative tolerance 1e-6, absolute 1e-9).
Exit status 0 only if every step ran and every comparison passed."""
import sys, os, json, hashlib, shutil, subprocess, tempfile, time
from pathlib import Path
ROOT = Path(__file__).resolve().parent; SRC = ROOT / 'real_data'
PINN = '--pinn' in sys.argv
STEPS = [  # (script, outputs compared)
    ('c14_env_analysis.py', ['c14_env.json']),
    ('nai_peakfit_analysis.py', ['nai_peakfit.json']),
    ('windows.py', ['windows.json']),
    ('windows2.py', ['windows2.json']),
    ('segment_fit.py', ['segment_fit.json']),
    ('segment_peak.py', ['segment_peak.json']),
    ('deadtime_profile.py', ['deadtime_profile.json']),
    ('kappa_whatif.py', ['kappa_whatif.json']),
    ('harmonised_days.py', ['harmonised_days.json']),
]
def pinn_same(a, b):
    """Network training depends slightly on the BLAS build, so compare the reported quantities with a 2% tolerance."""
    out = []
    for x, y in zip(a, b):
        for key in (('point',), ('deep8', 'mean'), ('blockpairs', 'interval'), ('lap', 'se_cond')):
            u, v = x, y
            for k in key: u, v = u[k], v[k]
            out += same(u, v, '/'.join(map(str, (x['w'],) + key)), 2e-2)
    return out if len(a) == len(b) else ['number of windows differs']
def sha(p): return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def same(a, b, path='', rtol=1e-6):
    if path.endswith('/sec'): return []   # wall-clock time
    if isinstance(a, dict) and isinstance(b, dict):
        if set(a) != set(b): return [path + ': keys differ']
        return [m for k in a for m in same(a[k], b[k], path + '/' + k, rtol)]
    if isinstance(a, list) and isinstance(b, list):
        if len(a) != len(b): return [path + ': length differs']
        return [m for i, (x, y) in enumerate(zip(a, b)) for m in same(x, y, path + '[%d]' % i, rtol)]
    if isinstance(a, (int, float)) and isinstance(b, (int, float)) and not isinstance(a, bool):
        return [] if abs(a - b) <= 1e-9 + rtol * max(abs(a), abs(b)) else [path + ': %r vs %r' % (a, b)]
    return [] if a == b else [path + ': %r vs %r' % (a, b)]
fails = []
def step(name, ok, detail=''):
    print(('PASS  ' if ok else 'FAIL  ') + name + (('  ' + detail) if detail else ''), flush=True)
    if not ok: fails.append(name)

# 1. input hashes
man = json.load(open(SRC / 'MANIFEST.json')); bad = [k for k, v in man.items() if not k.startswith('_') and isinstance(v, str) and len(v) == 64 and (SRC / k).exists() and sha(SRC / k) != v]
step('manifest hashes of shipped files', not bad, ', '.join(bad))

tmp = Path(tempfile.mkdtemp(prefix='pinn_run_')); work = tmp / 'real_data'; shutil.copytree(SRC, work)
env = dict(os.environ, MPLBACKEND='Agg', PYTHONHASHSEED='0')
def run(args, timeout=3600):
    t = time.time(); r = subprocess.run([sys.executable] + args, cwd=work, env=env, capture_output=True, text=True, timeout=timeout)
    return r, time.time() - t
for script, outs in STEPS:
    r, dt = run([script])
    if r.returncode != 0: step(script, False, 'exit %d: %s' % (r.returncode, r.stderr.strip().splitlines()[-1:] )); continue
    msgs = []
    for o in outs: msgs += [o + m for m in same(json.load(open(SRC / o)), json.load(open(work / o)))]
    step(script, not msgs, '%.0fs %s' % (dt, '; '.join(msgs[:3])))

# 2. PINN windows
sys.path[:0] = [str(work)]
if PINN:
    for rec in ['tl204', 'sr90', 'co60_tracked', 'co60_fixed', 'mn54_tracked', 'mn54_fixed', 'co60_peak', 'mn54_peak']:
        r, dt = run(['window_pinn2.py', rec, '40'], timeout=7200)
        f = 'window_pinn2_%s_60.json' % rec
        msgs = pinn_same(json.load(open(SRC / f)), json.load(open(work / f))) if r.returncode == 0 else ['exit %d' % r.returncode]
        step('window_pinn2.py ' + rec, not msgs, '%.0fs %s' % (dt, '; '.join(msgs[:3])))
else:
    code = ("import json,sys;import window_pinn2 as P;P.run('co60_peak',40,60,only=[0],outfile='smoke.json')")
    r, dt = run(['-c', code]); msgs = ['exit %d' % r.returncode] if r.returncode else pinn_same(json.load(open(SRC / 'window_pinn2_co60_peak_60.json'))[:1], json.load(open(work / 'smoke.json')))
    step('PINN window 0 of Co-60 (peak area) re-trained from scratch and compared', not msgs, '%.0fs %s' % (dt, '; '.join(msgs[:3])))
r, dt = run(['pinn_peak_compare.py']); msgs = ['exit %d' % r.returncode] if r.returncode else same(json.load(open(SRC / 'pinn_peak_compare.json')), json.load(open(work / 'pinn_peak_compare.json')))
step('pinn_peak_compare.py', not msgs, '; '.join(msgs[:3]))

# 3. notebook
r = subprocess.run([sys.executable, '-m', 'jupyter', 'nbconvert', '--to', 'notebook', '--execute', '--output', 'executed.ipynb', 'real_only_analysis.ipynb'], cwd=work, env=env, capture_output=True, text=True, timeout=900)
nb = json.load(open(work / 'executed.ipynb')) if r.returncode == 0 else {'cells': []}
errs = sum(1 for c in nb['cells'] if c['cell_type'] == 'code' for o in c.get('outputs', []) if o.get('output_type') == 'error')
step('notebook real_only_analysis.ipynb executes', r.returncode == 0 and errs == 0, '%d cells' % len(nb['cells']))
shutil.rmtree(tmp, ignore_errors=True)
print('\n%s' % ('ALL CHECKS PASSED' if not fails else 'FAILED: ' + ', '.join(fails))); sys.exit(1 if fails else 0)
