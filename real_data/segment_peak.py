"""Level-step (segmented) fits redone on the peak-area series. Compares: no step; the earlier step choices; data-supported-only steps."""
import sys, json, numpy as np
from pathlib import Path
HERE = Path(__file__).resolve().parent; sys.path[:0] = [str(HERE)]
import windows as W, windows2 as W2, segment_fit as SF
R = W.records(extra=True); out = {}
EV = json.load(open(HERE / 'events.json'))
for name, key, ev_sets in [('co60_peak', 'co60', {'none': [], 'day71 (earlier choice)': [71.035]}),
                           ('mn54_peak', 'mn54', {'none': [], 'day154 (supported: -0.35+-0.03%)': [153.87], 'day182.5 (earlier choice)': [182.548], 'day154+182.5': [153.87, 182.548]})]:
    t, y, mod, YEAR, t0, ev = R[name]; lam_ref, sd = W2.ref(name, 'primary'); out[name] = {}
    for lab, e in ev_sets.items():
        b = [x / YEAR for x in e]; f = SF.seg_fit(t, y, b)
        d = {k: (float(v) if np.isscalar(v) else None) for k, v in f.items() if np.isscalar(v)}
        lam = f['lam']; se = f.get('se', None)
        out[name][lab] = dict(lam=float(lam), se=float(se) if se is not None else None, diff_pct=100 * (lam / lam_ref - 1), keys=list(f.keys()))
        print(name, lab, 'lam %.5f diff %+.2f%%' % (lam, 100 * (lam / lam_ref - 1)), 'se', se)
json.dump(out, open(HERE / 'segment_peak.json', 'w'), indent=1)
