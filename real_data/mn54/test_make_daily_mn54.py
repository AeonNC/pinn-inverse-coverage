"""Self-test of make_daily_mn54.py on a small synthetic file in the Mendeley layout (two gains, a blank cell, three days).
The expected sums are computed independently by a brute-force energy loop."""
import os, sys, random, tempfile
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import make_daily_mn54 as m
random.seed(1)
rows, exp = [], {}
gains = [(1.531862, -11.2678), (1.516866, -9.3193)]
t = 0
import datetime as dt
start = dt.datetime(2014, 11, 30, 13, 56, 4)
for i in range(30):
    s = start + dt.timedelta(minutes=100 * i)
    sl, of = gains[0] if i < 18 else gains[1]
    ch = [random.randint(0, 50) for _ in range(2048)]
    blank = (i == 25)
    cells = [str(v) for v in ch]
    if blank: cells[430] = ""                      # a missing count inside the lower sideband
    rows.append(",".join([f"{s.month}/{s.day}/{s.year}", s.strftime("%H:%M:%S"), "1800", "1983.35", "9.24%", str(sl), str(of), "1", "2048"] + cells))
    day = int((s - start).total_seconds() // 86400)
    e = exp.setdefault(day, [0, 0, 0, 0, False])
    e[0] += 1; e[1] += 1800
    for c in range(2048):
        e0, e1 = sl * c + of, sl * (c + 1) + of
        v = ch[c] if not (blank and c == 430) else 0
        if 750 <= e0 and e1 < 920: e[2] += v
        elif (640 <= e0 and e1 < 750) or (920 <= e0 and e1 < 1030): e[3] += v
    if blank: e[4] = True
p = os.path.join(tempfile.mkdtemp(), "x.csv")
open(p, "w").write("Acq Date,Acq Time,LiveTime,RealTime,DeadTime,Slope,Offset,Integral,NoOfChannels\r\n" + "\r\n".join(rows) + "\r\n")
out = m.reduce_file(p).split(";")
want = [d for d in sorted(exp) if not exp[d][4]]
assert len(out) == len(want), (out, want)
for rec, d in zip(out, want):
    f = rec.split(",")
    assert [int(f[0]), int(f[1]), int(f[2]), int(f[3]), int(f[4])] == [d, exp[d][0], exp[d][1], exp[d][2], exp[d][3]], (rec, exp[d])
print("self-test passed:", len(out), "day records; blank-cell day dropped:", len(exp) - len(out))
