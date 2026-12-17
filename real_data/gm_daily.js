// Raw Geiger-Muller / liquid-scintillation count files (Goddard et al. 2020, Mendeley Data 10.17632/tfcc3jk869.1) -> daily records.
// Input rows: "M/D/YYYY,H:MM:SS,counts" (stop time of each counting interval).  Output: "day,n_intervals,sum_counts,mean_time" joined by ';'.
//   mode 'epochday' : day = floor(t/86400) of the clock time read as written (UTC, no time zone)  -> daily_raw.txt of Tl-204; mean_time in days since 1970-01-01
//   mode 'block24'  : day = floor((t - t_first)/86400) -> daily_sr90.txt of Sr-90 (24-h blocks from the first record); mean_time in days since the first record
// mean_time is written with at most 5 decimals (trailing zeros dropped).  No row is dropped here; day rules (e.g. >= 36 intervals) are applied by the loaders.
// node gm_daily.js RAW.csv epochday|block24 > daily.txt
class GMDaily {
  constructor(mode) { this.mode = mode; this.days = {}; this.t0 = null; this.header = true; this.nrows = 0; }
  push(L) {
    if (this.header) { this.header = false; return; }
    if (!L) return;
    const f = L.split(','); const d = f[0].split('/'), t = f[1].split(':');
    const sec = Date.UTC(+d[2], +d[0] - 1, +d[1], +t[0], +t[1], +t[2]) / 1000; this.nrows++;
    if (this.t0 === null) this.t0 = sec;
    const rel = this.mode === 'epochday' ? sec / 86400 : (sec - this.t0) / 86400;
    const k = Math.floor(rel);
    const o = this.days[k] = this.days[k] || { n: 0, s: 0, t: 0 };
    o.n++; o.s += +f[2]; o.t += rel;
  }
  finish() {
    const ks = Object.keys(this.days).map(Number).sort((a, b) => a - b);
    const fmt = x => Number(x.toFixed(5)).toString();
    return { text: ks.map(k => [k, this.days[k].n, this.days[k].s, fmt(this.days[k].t / this.days[k].n)].join(',')).join(';'), nrows: this.nrows, ndays: ks.length };
  }
}
if (typeof module !== 'undefined') module.exports = { GMDaily };
if (typeof require !== 'undefined' && typeof module !== 'undefined' && require.main === module) {
  const R = new GMDaily(process.argv[3] || 'epochday');
  for (const L of require('fs').readFileSync(process.argv[2], 'latin1').split('\r\n')) R.push(L);
  const o = R.finish(); process.stderr.write('rows ' + o.nrows + ', days ' + o.ndays + '\n'); process.stdout.write(o.text);
}
