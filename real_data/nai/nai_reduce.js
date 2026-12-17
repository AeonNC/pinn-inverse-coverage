// Reduce raw NaI(Tl) spectra (Goddard et al. 2020, Data in Brief 31, 105828; Mendeley Data 10.17632/tfcc3jk869.1) to a daily record.
// One Reducer works in node and in a browser (no file access inside the class: lines are pushed one by one).
//
// Per spectrum:  channel c has the energy span [sl*c+of, sl*(c+1)+of) of ITS OWN stored calibration.
//   mode 'fixed'  : windows are applied to that stored energy scale (this is the reduction of the first manuscript version for Mn-54).
//   mode 'track'  : the detector gain drifts (the stored calibration does not follow it), so the position of one reference line is
//                   measured in every spectrum and the energy scale is rescaled by  f = E_line / E_centroid  before the windows are applied
//                   (peak stabilisation, multiplicative).  Centroid = centre of mass of the channels above half the peak height within +-20
//                   channels of the highest 5-channel sum found inside the search window.
// A channel is used when its whole span lies inside a window.  Day = floor((t - t_first)/86400 s), clock time read as written.
// A day with an empty or non-numeric count inside the used windows is dropped.
// Output: records 'day,n,live_s,roi,sideband,mean_time_days,mean_centroid_keV' joined by ';'
//   (mean_centroid_keV: mean over the day's spectra of the line centroid on the STORED energy scale; 'fixed' mode still reports it).
//
// node nai_reduce.js RAW.csv --mode fixed|track --line E --search LO HI --roi LO HI --sb LO HI [--sb LO HI] > daily.txt
//   Mn-54 : --line 834.848 --search 780 900  --roi 750 920   --sb 640 750 --sb 920 1030   (net rate = roi - 170/220*sideband)
//   Co-60 : --line 1332.492 --search 1250 1420 --roi 1000 1400 --sb 1400 1700             (net rate = roi - 400/300*sideband)
class Reducer {
  constructor(cfg) { this.cfg = cfg; this.days = {}; this.t0 = null; this.header = true; this.nrows = 0; this.gains = {}; this.first = {}; }
  static inside(e0, e1, w) { return e0 >= w[0] && e1 < w[1]; }
  centroid(vals, sl, of) {           // returns centre of mass in channel units (left edge = c) or null
    const [lo, hi] = this.cfg.search; let best = -1, bc = -1;
    const cLo = Math.max(2, Math.ceil((lo - of) / sl)), cHi = Math.min(2045, Math.floor((hi - of) / sl));
    for (let c = cLo; c <= cHi; c++) {
      const s = vals[c - 2] + vals[c - 1] + vals[c] + vals[c + 1] + vals[c + 2];
      if (s > best) { best = s; bc = c; }
    }
    if (bc < 0) return null;
    const h = best / 5; let sw = 0, swc = 0;
    for (let c = bc - 20; c <= bc + 20; c++) if (vals[c] > 0.5 * h) { sw += vals[c]; swc += vals[c] * (c + 0.5); }
    return swc / sw;
  }
  push(L) {
    if (this.header) { this.header = false; return; }
    if (!L) return;
    const cfg = this.cfg, f = L.split(','); this.nrows++;
    const d = f[0].split('/'), t = f[1].split(':');
    const sec = Date.UTC(+d[2], +d[0] - 1, +d[1], +t[0], +t[1], +t[2]) / 1000;
    if (this.t0 === null) this.t0 = sec;
    const live = +f[2], sl = +f[5], of = +f[6];
    const key = sl + '/' + of; this.gains[key] = (this.gains[key] || 0) + 1;
    if (!(key in this.first)) this.first[key] = (sec - this.t0) / 86400;   // days after the first spectrum at which this calibration first appears
    const vals = new Float64Array(2048);
    for (let c = 0; c < 2048; c++) { const r = f[9 + c]; vals[c] = (r === '' || r === undefined) ? NaN : +r; }
    let ecen = NaN, scale = 1;
    const cen = this.centroid(vals.map(v => (isNaN(v) ? 0 : v)), sl, of);
    if (cen !== null) { ecen = sl * cen + of; if (cfg.mode === 'track') scale = cfg.line / ecen; }
    let roi = 0, sb = 0, nan = 0;
    for (let c = 0; c < 2048; c++) {
      const e0 = scale * (sl * c + of), e1 = scale * (sl * (c + 1) + of);
      const inR = Reducer.inside(e0, e1, cfg.roi); let inS = false;
      if (!inR) for (const w of cfg.sb) if (Reducer.inside(e0, e1, w)) { inS = true; break; }
      if (!(inR || inS)) continue;
      const v = vals[c]; if (isNaN(v)) { nan++; continue; }
      if (inR) roi += v; else sb += v;
    }
    const k = Math.floor((sec - this.t0) / 86400);
    const o = this.days[k] = this.days[k] || { n: 0, live: 0, roi: 0, sb: 0, t: 0, nan: 0, pk: 0, npk: 0 };
    o.n++; o.live += live; o.roi += roi; o.sb += sb; o.t += (sec - this.t0) / 86400; o.nan += nan;
    if (!isNaN(ecen)) { o.pk += ecen; o.npk++; }
  }
  finish() {
    const ks = Object.keys(this.days).map(Number).sort((a, b) => a - b);
    const dropped = ks.filter(k => this.days[k].nan > 0);
    const rows = ks.filter(k => this.days[k].nan === 0).map(k => { const o = this.days[k];
      return [k, o.n, o.live, o.roi, o.sb, (o.t / o.n).toFixed(3), (o.pk / Math.max(1, o.npk)).toFixed(3)].join(','); });
    return { text: rows.join(';'), dropped, nrows: this.nrows, gains: this.gains, first: this.first, ndays: ks.length };
  }
}
if (typeof module !== 'undefined') module.exports = { Reducer };
if (typeof require !== 'undefined' && typeof module !== 'undefined' && require.main === module) {
  const a = process.argv.slice(2), cfg = { mode: 'track', sb: [] };
  const file = a[0];
  for (let i = 1; i < a.length; i++) {
    if (a[i] === '--mode') cfg.mode = a[++i];
    else if (a[i] === '--line') cfg.line = +a[++i];
    else if (a[i] === '--search') cfg.search = [+a[++i], +a[++i]];
    else if (a[i] === '--roi') cfg.roi = [+a[++i], +a[++i]];
    else if (a[i] === '--sb') cfg.sb.push([+a[++i], +a[++i]]);
  }
  const R = new Reducer(cfg);
  const lines = require('fs').readFileSync(file, 'latin1').split('\r\n');
  for (const L of lines) R.push(L);
  const o = R.finish();
  process.stderr.write('rows ' + o.nrows + ', days ' + o.ndays + ', dropped ' + JSON.stringify(o.dropped) + ', calibrations ' + JSON.stringify(o.gains) + ', first seen (days) ' + JSON.stringify(o.first) + '\n');
  process.stdout.write(o.text);
}
