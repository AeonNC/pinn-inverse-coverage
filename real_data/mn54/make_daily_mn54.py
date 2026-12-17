"""Reduce the raw Mn-54 NaI(Tl) spectra to the daily net 835-keV file daily_mn54.txt.

Input : NaI_Mn-54_30Nov2014to1May2016.csv from Goddard et al., Data in Brief 31 (2020) 105828,
        Mendeley Data DOI 10.17632/tfcc3jk869.1 (161,713,458 bytes; SHA-256 below). One spectrum per row:
        Acq Date, Acq Time, LiveTime, RealTime, DeadTime, Slope, Offset, Integral, NoOfChannels, then 2048 channel counts.
Output: one record per 24-h block, "day,n_spectra,live_s,roi_counts,sideband_counts,mean_time_days", records joined by ';'.
        Net rate used by problem_mn.py = (roi - k*sideband)/live with k = 170/220.

Reduction rules (they reproduce the committed daily_mn54.txt byte for byte, see README):
  * channel c has the energy span [slope*c + offset, slope*(c+1) + offset) of its own spectrum (the gain changed twice);
    a channel is used when its whole span lies inside a window: ROI [750, 920) keV; sidebands [640, 750) and [920, 1030) keV.
  * day = floor((t - t_first)/86400 s), t = Acq Date + Acq Time read as a plain clock time (no time zone), t_first = first spectrum.
  * mean_time_days = mean of (t - t_first)/86400 over the spectra of the day, written with 3 decimals.
  * a day with any empty or non-numeric count inside the three windows is dropped (this removes day 336 only).
Usage: python make_daily_mn54.py RAW.csv [--out FILE] [--check]    (--check compares with the committed daily_mn54.txt)
"""
import sys, os, hashlib, calendar, argparse
from datetime import datetime

RAW_NAME = "NaI_Mn-54_30Nov2014to1May2016.csv"
RAW_SHA256 = "7859032219a90d33dea3cd92af097cf3ba789dfa58af5f8c7ff3bd47c1e70aed"
ROI = (750.0, 920.0)
SIDEBANDS = ((640.0, 750.0), (920.0, 1030.0))
N_HEAD = 9          # metadata columns before the channel counts


def _inside(e0, e1, win):
    return e0 >= win[0] and e1 < win[1]


def classify(slope, offset, nch=2048):
    """Return (roi_channels, sideband_channels) for one spectrum."""
    roi, sb = [], []
    for c in range(nch):
        e0, e1 = slope * c + offset, slope * (c + 1) + offset
        if _inside(e0, e1, ROI):
            roi.append(c)
        elif any(_inside(e0, e1, w) for w in SIDEBANDS):
            sb.append(c)
    return roi, sb


def reduce_file(path):
    days, t0, cache = {}, None, {}
    with open(path, newline="") as fh:
        next(fh)                                        # header
        for line in fh:
            line = line.rstrip("\r\n")
            if not line:
                continue
            f = line.split(",")
            sec = calendar.timegm(datetime.strptime(f[0] + " " + f[1], "%m/%d/%Y %H:%M:%S").timetuple())
            if t0 is None:
                t0 = sec
            live, slope, offset = float(f[2]), float(f[5]), float(f[6])
            key = (slope, offset)
            if key not in cache:
                cache[key] = classify(slope, offset)
            roi_ch, sb_ch = cache[key]
            roi = sb = 0
            nan = 0
            for c in roi_ch:
                v = f[N_HEAD + c]
                try: roi += int(v)
                except ValueError: nan += 1
            for c in sb_ch:
                v = f[N_HEAD + c]
                try: sb += int(v)
                except ValueError: nan += 1
            d = days.setdefault((sec - t0) // 86400, dict(n=0, live=0.0, roi=0, sb=0, t=0.0, nan=0))
            d["n"] += 1; d["live"] += live; d["roi"] += roi; d["sb"] += sb
            d["t"] += (sec - t0) / 86400.0; d["nan"] += nan
    rows = []
    for k in sorted(days):
        d = days[k]
        if d["nan"]:
            print("dropped day %d (%d missing counts inside the windows)" % (k, d["nan"]), file=sys.stderr)
            continue
        live = int(d["live"]) if d["live"] == int(d["live"]) else d["live"]
        rows.append("%d,%d,%s,%d,%d,%.3f" % (k, d["n"], live, d["roi"], d["sb"], d["t"] / d["n"]))
    return ";".join(rows)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("raw"); ap.add_argument("--out"); ap.add_argument("--check", action="store_true")
    a = ap.parse_args()
    h = hashlib.sha256(open(a.raw, "rb").read()).hexdigest()
    print("raw file SHA-256 %s (%s)" % (h, "matches the Mendeley listing" if h == RAW_SHA256 else "DIFFERS from " + RAW_SHA256))
    text = reduce_file(a.raw)
    here = os.path.dirname(os.path.abspath(__file__))
    if a.out:
        open(a.out, "w").write(text); print("wrote", a.out)
    if a.check:
        ref = open(os.path.join(here, "daily_mn54.txt")).read().strip()
        ok = text == ref
        print("rows:", text.count(";") + 1, "| identical to committed daily_mn54.txt:", ok)
        if not ok:
            for i, (x, y) in enumerate(zip(text.split(";"), ref.split(";"))):
                if x != y: print("first difference at record", i, "\n new:", x, "\n old:", y); break
        sys.exit(0 if ok else 1)
