import { mulberry32 } from './stats.js';

// Map values linearly into [0.04, 0.96] (leaving a margin for thumbnails)
export function toUnit(values) {
  let lo = Infinity, hi = -Infinity;
  for (const v of values) { if (v < lo) lo = v; if (v > hi) hi = v; }
  const span = hi - lo || 1;
  return { unit: Float64Array.from(values, v => 0.04 + 0.92 * (v - lo) / span), lo, hi };
}

// Push overlapping thumbnails apart. Positions are in unit space; `r` is the
// thumbnail radius in the same space. Displacement is capped so that a point
// can never drift far from where the data actually places it.
export function declutter(xs, ys, r, iterations = 40, seed = 1) {
  const n = xs.length;
  const px = Float64Array.from(xs), py = Float64Array.from(ys);
  const rnd = mulberry32(seed);
  const maxMove = r * 4;
  const cell = r * 2;
  for (let it = 0; it < iterations; it++) {
    const grid = new Map();
    for (let i = 0; i < n; i++) {
      const key = Math.floor(px[i] / cell) + ',' + Math.floor(py[i] / cell);
      (grid.get(key) || grid.set(key, []).get(key)).push(i);
    }
    const dx = new Float64Array(n), dy = new Float64Array(n);
    for (let i = 0; i < n; i++) {
      const cx = Math.floor(px[i] / cell), cy = Math.floor(py[i] / cell);
      for (let gx = cx - 1; gx <= cx + 1; gx++) for (let gy = cy - 1; gy <= cy + 1; gy++) {
        const bucket = grid.get(gx + ',' + gy);
        if (!bucket) continue;
        for (const j of bucket) {
          if (j <= i) continue;
          let vx = px[j] - px[i], vy = py[j] - py[i];
          let d = Math.hypot(vx, vy);
          if (d >= cell) continue;
          if (d < 1e-9) { vx = rnd() - 0.5; vy = rnd() - 0.5; d = Math.hypot(vx, vy) || 1; }
          const push = (cell - d) / 2 * 0.5;
          vx /= d; vy /= d;
          dx[i] -= vx * push; dy[i] -= vy * push;
          dx[j] += vx * push; dy[j] += vy * push;
        }
      }
    }
    for (let i = 0; i < n; i++) {
      let nx = px[i] + dx[i], ny = py[i] + dy[i];
      const ox = nx - xs[i], oy = ny - ys[i], od = Math.hypot(ox, oy);
      if (od > maxMove) { nx = xs[i] + ox / od * maxMove; ny = ys[i] + oy / od * maxMove; }
      px[i] = nx; py[i] = ny;
    }
  }
  return { x: px, y: py };
}

// Diverging blue–grey–red for signed z-scores; t in [0,1]
export function divergingColour(t) {
  t = Math.max(0, Math.min(1, t));
  const a = [49, 104, 190], m = [236, 236, 232], b = [200, 52, 52];
  const [c0, c1, u] = t < 0.5 ? [a, m, t * 2] : [m, b, (t - 0.5) * 2];
  const c = c0.map((v, i) => Math.round(v + (c1[i] - v) * u));
  return `rgb(${c[0]},${c[1]},${c[2]})`;
}

export const PALETTE = ['#e6194b', '#3cb44b', '#4363d8', '#f58231', '#911eb4', '#2aa7a7', '#c2a000', '#f032e6', '#7a5230', '#6b8e23'];
export const OTHER_COLOUR = '#999';

export function centuryLabel(year) {
  if (year == null || Number.isNaN(year)) return '';
  if (year < 1) return 'before 1st c.';
  const c = Math.floor((year - 1) / 100) + 1;
  const s = c % 100 >= 11 && c % 100 <= 13 ? 'th' : ({ 1: 'st', 2: 'nd', 3: 'rd' }[c % 10] || 'th');
  return `${c}${s} c.`;
}
