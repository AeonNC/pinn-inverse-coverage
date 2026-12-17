// Same reduction as make_daily_mn54.py, in JavaScript. This is the version that was run on the full 162 MB file
// (in a browser, on fetched bytes) and reproduced daily_mn54.txt byte for byte (SHA-256 4c633ac5...f73cf).
// Usage: node make_daily_mn54.js NaI_Mn-54_30Nov2014to1May2016.csv > daily_mn54_new.txt
const fs = require('fs');
const txt = fs.readFileSync(process.argv[2], 'latin1');
const lines = txt.split('\r\n');
const inside = (e0, e1, lo, hi) => e0 >= lo && e1 < hi;
const days = {}; let t0 = null;
for (let i = 1; i < lines.length; i++) {
  const L = lines[i]; if (!L) continue;
  const f = L.split(','); const d = f[0].split('/'), t = f[1].split(':');
  const sec = Date.UTC(+d[2], +d[0] - 1, +d[1], +t[0], +t[1], +t[2]) / 1000; if (t0 === null) t0 = sec;
  const live = +f[2], sl = +f[5], of = +f[6]; let roi = 0, sb = 0, nan = 0;
  for (let c = 0; c < 2048; c++) {
    const e0 = sl * c + of, e1 = sl * (c + 1) + of;
    const inR = inside(e0, e1, 750, 920), inS = inside(e0, e1, 640, 750) || inside(e0, e1, 920, 1030);
    if (!(inR || inS)) continue;
    const raw = f[9 + c]; if (raw === '' || isNaN(+raw)) { nan++; continue; }
    if (inR) roi += +raw; else sb += +raw;
  }
  const k = Math.floor((sec - t0) / 86400);
  const o = days[k] = days[k] || { n: 0, live: 0, roi: 0, sb: 0, t: 0, nan: 0 };
  o.n++; o.live += live; o.roi += roi; o.sb += sb; o.t += (sec - t0) / 86400; o.nan += nan;
}
const rows = Object.keys(days).map(Number).sort((a, b) => a - b).filter(k => days[k].nan === 0)
  .map(k => [k, days[k].n, days[k].live, days[k].roi, days[k].sb, (days[k].t / days[k].n).toFixed(3)].join(','));
process.stdout.write(rows.join(';'));
