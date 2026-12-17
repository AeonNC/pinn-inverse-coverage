// Provenance note (17 Dec 2026): the tables co60/daily_co60_peakfit.txt and mn54/daily_mn54_peakfit.txt were produced by running the functions below in a browser tab
//   (Accumulator + per-day fits, same models and windows). The 3-window fits were run on the daily sums. Mn-54 day 336 (31 spectra) had 4 non-finite channels in the summed
//   spectrum (channels 278, 281, 438, 441; cause not traced to a spectrum); channels 438 and 441 lie in the two wider windows and were replaced by the mean of their
//   neighbours for those two fits only; the main window (470-650) is unaffected.  Spectra: Co 25,780 in 548 days, Mn 22,686 in 518 days; LiveTime = 1800 s for every spectrum.
// Peak-area / line-position reduction of the raw NaI(Tl) spectra (Goddard et al. 2020, Data in Brief 31, 105828; Mendeley Data 10.17632/tfcc3jk869.1).
// Replaces the ROI-sum + one-line rescaling of nai_reduce.js by a fit.  Written to run in a browser page (the Mendeley files could not be fetched from the shell).
// Step 1 (accumulate): per 24-h block (day = floor((t - t_first)/86400 s), as in nai_reduce.js) the channel counts of all spectra are SUMMED, together with
//   n, LiveTime, RealTime, DeadTime (%, as written in the file), mean time, stored slope/offset.  Blank counts inside channels 400-1099 are counted (nanw).
// Step 2 (fit): per day a weighted least-squares fit (Neyman weights 1/max(y,1), Levenberg-Marquardt, numerical Jacobian) of
//   Co-60 : two Gaussians (1173.228 and 1332.492 keV lines) + quadratic background, sigma_i = s*sqrt(mu_i) (mu in channels), 8 parameters; channel windows [690,960] (main), [700,950], [650,1000]
//   Mn-54 : one Gaussian (834.848 keV) + quadratic background, sigma = s*sqrt(mu), 6 parameters; channel windows [470,650] (main), [440,680], [400,720]
// Area = amplitude * sigma * sqrt(2 pi) in counts.  Position mu in channel units (mid-channel = c + 0.5).  Day rate = area / sum(LiveTime).
// Co-60 gain and offset of the day from the two fitted positions:  gain = (1332.492 - 1173.228)/(mu2 - mu1) keV per channel,  offset = 1173.228 - gain*mu1.
// The fits of the daily SUM assume the gain is constant within a day (stored-scale drift is about 1.5 % over 18 months, i.e. ~0.003 % per day).
// Output: one record per day.  Main-window fit is used for results; the other windows are the specification curve.
const LINES = { co: [1173.228, 1332.492], mn: [834.848] };
const WINDOWS = { co: [[690, 960], [700, 950], [650, 1000]], mn: [[470, 650], [440, 680], [400, 720]] };

function lm(y, c0, c1, p0, model, lo, hi) {
  const n = c1 - c0, np = p0.length; const w = new Float64Array(n);
  for (let i = 0; i < n; i++) w[i] = 1 / Math.max(y[c0 + i], 1);
  let p = p0.slice(), lam = 1e-3;
  const res = (p) => { const r = new Float64Array(n); let s = 0; for (let i = 0; i < n; i++) { const e = y[c0 + i] - model(p, c0 + i); r[i] = e; s += e * e * w[i]; } return [r, s]; };
  let [r, S] = res(p);
  for (let it = 0; it < 80; it++) {
    const J = [];
    for (let k = 0; k < np; k++) { const h = Math.max(1e-6, Math.abs(p[k]) * 1e-6); const q = p.slice(); q[k] += h; const col = new Float64Array(n); for (let i = 0; i < n; i++) col[i] = (model(q, c0 + i) - model(p, c0 + i)) / h; J.push(col); }
    const A = Array.from({ length: np }, () => new Float64Array(np)), g = new Float64Array(np);
    for (let a = 0; a < np; a++) { for (let i = 0; i < n; i++) g[a] += J[a][i] * r[i] * w[i]; for (let b = a; b < np; b++) { let s = 0; for (let i = 0; i < n; i++) s += J[a][i] * J[b][i] * w[i]; A[a][b] = A[b][a] = s; } }
    let ok = false;
    for (let tr = 0; tr < 12; tr++) {
      const M = A.map((row, a) => { const rr = Array.from(row); rr[a] *= (1 + lam); return rr; }); const b = Array.from(g); const m = np;
      for (let a = 0; a < m; a++) { let piv = a; for (let k = a + 1; k < m; k++) if (Math.abs(M[k][a]) > Math.abs(M[piv][a])) piv = k; [M[a], M[piv]] = [M[piv], M[a]]; [b[a], b[piv]] = [b[piv], b[a]]; const d = M[a][a] || 1e-30; for (let k = a + 1; k < m; k++) { const f = M[k][a] / d; for (let l = a; l < m; l++) M[k][l] -= f * M[a][l]; b[k] -= f * b[a]; } }
      const dx = new Array(m); for (let a = m - 1; a >= 0; a--) { let s = b[a]; for (let l = a + 1; l < m; l++) s -= M[a][l] * dx[l]; dx[a] = s / M[a][a]; }
      const q = p.map((v, k) => Math.min(hi[k], Math.max(lo[k], v + dx[k]))); const [r2, S2] = res(q);
      if (isFinite(S2) && S2 < S) { const rel = (S - S2) / S; p = q; r = r2; S = S2; lam = Math.max(lam / 5, 1e-9); ok = true; if (rel < 1e-10) it = 1e9; break; }
      lam *= 8;
    }
    if (!ok) break;
  }
  return { p, chi2: S, dof: n - np };
}
const coModel = (p, c) => { const x = (c - 800) / 100, m = c + 0.5; const s1 = p[7] * Math.sqrt(p[5]), s2 = p[7] * Math.sqrt(p[6]); return p[0] + p[1] * x + p[2] * x * x + p[3] * Math.exp(-0.5 * ((m - p[5]) / s1) ** 2) + p[4] * Math.exp(-0.5 * ((m - p[6]) / s2) ** 2); };
const mnModel = (p, c) => { const x = (c - 550) / 100, m = c + 0.5; const s = p[5] * Math.sqrt(p[4]); return p[0] + p[1] * x + p[2] * x * x + p[3] * Math.exp(-0.5 * ((m - p[4]) / s) ** 2); };
function fitCo(v, c0, c1, pw) {
  let p0;
  if (pw) p0 = pw.slice(); else {
    const ys = (a, b) => { let m = -1, mc = 0; for (let c = a; c < b; c++) { const s = v[c - 2] + v[c - 1] + v[c] + v[c + 1] + v[c + 2]; if (s > m) { m = s; mc = c; } } return [mc, m / 5]; };
    const [a1, h1] = ys(730, 825), [a2, h2] = ys(835, 925); const bg = (v[c0] + v[c0 + 1] + v[c1 - 2] + v[c1 - 1]) / 4;
    p0 = [bg, 0, 0, Math.max(h1 - bg, 1), Math.max(h2 - bg, 1), a1 + 0.5, a2 + 0.5, 0.75];
  }
  const lo = [-1e12, -1e12, -1e12, 0, 0, 600, 700, 0.2], hi = [1e12, 1e12, 1e12, 1e12, 1e12, 1000, 1100, 2];
  const r = lm(v, c0, c1, p0, coModel, lo, hi), p = r.p;
  r.A1 = p[3] * p[7] * Math.sqrt(p[5]) * Math.sqrt(2 * Math.PI); r.A2 = p[4] * p[7] * Math.sqrt(p[6]) * Math.sqrt(2 * Math.PI); return r;
}
function fitMn(v, c0, c1, pw) {
  let p0;
  if (pw) p0 = pw.slice(); else {
    let m = -1, mc = 0; for (let c = 500; c < 610; c++) { const s = v[c - 2] + v[c - 1] + v[c] + v[c + 1] + v[c + 2]; if (s > m) { m = s; mc = c; } }
    const h = m / 5, bg = (v[c0] + v[c0 + 1] + v[c1 - 2] + v[c1 - 1]) / 4; p0 = [bg, 0, 0, Math.max(h - bg, 1), mc + 0.5, 0.6];
  }
  const lo = [-1e12, -1e12, -1e12, 0, 480, 0.2], hi = [1e12, 1e12, 1e12, 1e12, 650, 2];
  const r = lm(v, c0, c1, p0, mnModel, lo, hi), p = r.p; r.A = p[3] * p[5] * Math.sqrt(p[4]) * Math.sqrt(2 * Math.PI); return r;
}
class Accumulator {
  constructor() { this.days = {}; this.t0 = null; this.header = true; this.nrows = 0; this.calib = {}; }
  push(l) {
    if (this.header) { this.header = false; return; } if (!l) return;
    const f = l.split(','), d = f[0].split('/'), t = f[1].split(':');
    const sec = Date.UTC(+d[2], +d[0] - 1, +d[1], +t[0], +t[1], +t[2]) / 1000; if (this.t0 === null) this.t0 = sec;
    const live = +f[2], real = +f[3], dead = parseFloat(f[4]), sl = +f[5], of = +f[6]; const key = sl + '/' + of; this.calib[key] = (this.calib[key] || 0) + 1;
    const k = Math.floor((sec - this.t0) / 86400);
    const o = this.days[k] = this.days[k] || { n: 0, live: 0, real: 0, dead: 0, tm: 0, nanw: 0, sl: 0, of: 0, v: new Float64Array(2048) };
    o.n++; o.live += live; o.real += real; o.dead += dead; o.tm += (sec - this.t0) / 86400; o.sl += sl; o.of += of; const v = o.v;
    for (let c = 0; c < 2048; c++) { const r = f[9 + c]; if (r === '' || r === undefined) { if (c >= 400 && c < 1100) o.nanw++; } else v[c] += +r; }
    this.nrows++;
  }
  fitAll(kind) {
    const W = WINDOWS[kind], out = [];
    for (const k of Object.keys(this.days).map(Number).sort((a, b) => a - b)) {
      const o = this.days[k]; const rec = { day: k, n: o.n, live: o.live, real: o.real, dead_pct: o.dead / o.n, tm: o.tm / o.n, sl: o.sl / o.n, of: o.of / o.n, nanw: o.nanw, fits: [] };
      let prev = null;
      for (let w = 0; w < W.length; w++) {
        let r = null; try { r = kind === 'co' ? fitCo(o.v, W[w][0], W[w][1], w === 0 ? null : prev) : fitMn(o.v, W[w][0], W[w][1], w === 0 ? null : prev); } catch (e) { r = null; }
        if (!r || !isFinite(r.chi2)) { rec.fits.push(null); continue; } if (w === 0) prev = r.p;
        rec.fits.push(kind === 'co' ? { A1: r.A1, A2: r.A2, m1: r.p[5], m2: r.p[6], s: r.p[7], chi: r.chi2 / r.dof } : { A: r.A, m: r.p[4], s: r.p[5], chi: r.chi2 / r.dof });
      }
      out.push(rec);
    }
    return out;
  }
}
if (typeof module !== 'undefined') module.exports = { Accumulator, fitCo, fitMn, lm, LINES, WINDOWS };
