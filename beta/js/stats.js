// Pure numeric helpers (no DOM) so they can be unit-tested in node.

export function mean(a) {
  let s = 0;
  for (let i = 0; i < a.length; i++) s += a[i];
  return a.length ? s / a.length : NaN;
}

export function std(a, m = mean(a)) {
  if (a.length < 2) return 0;
  let s = 0;
  for (let i = 0; i < a.length; i++) s += (a[i] - m) ** 2;
  return Math.sqrt(s / (a.length - 1));
}

export function zscore(a) {
  const m = mean(a), s = std(a, m) || 1;
  return Float64Array.from(a, v => (v - m) / s);
}

// Average ranks (ties share the mean rank), 0-based.
export function ranks(a) {
  const idx = Array.from(a.keys ? a.keys() : a, (_, i) => i).sort((i, j) => a[i] - a[j]);
  const r = new Float64Array(a.length);
  for (let i = 0; i < idx.length;) {
    let j = i;
    while (j + 1 < idx.length && a[idx[j + 1]] === a[idx[i]]) j++;
    const avg = (i + j) / 2;
    for (let k = i; k <= j; k++) r[idx[k]] = avg;
    i = j + 1;
  }
  return r;
}

// Rank mapped to [0,1] (percentile)
export function percentile(a) {
  const r = ranks(a), d = Math.max(1, a.length - 1);
  return Float64Array.from(r, v => v / d);
}

export function pearson(a, b) {
  const n = a.length;
  if (n < 3) return NaN;
  const ma = mean(a), mb = mean(b);
  let sab = 0, saa = 0, sbb = 0;
  for (let i = 0; i < n; i++) {
    const da = a[i] - ma, db = b[i] - mb;
    sab += da * db; saa += da * da; sbb += db * db;
  }
  return saa && sbb ? sab / Math.sqrt(saa * sbb) : NaN;
}

export function spearman(a, b) {
  return pearson(ranks(a), ranks(b));
}

// Least squares y = slope*x + intercept
export function linfit(x, y) {
  const mx = mean(x), my = mean(y);
  let sxy = 0, sxx = 0;
  for (let i = 0; i < x.length; i++) { sxy += (x[i] - mx) * (y[i] - my); sxx += (x[i] - mx) ** 2; }
  const slope = sxx ? sxy / sxx : 0;
  return { slope, intercept: my - slope * mx };
}

export function dot(a, b) {
  let s = 0;
  for (let i = 0; i < a.length; i++) s += a[i] * b[i];
  return s;
}

export function normalise(v) {
  let n = 0;
  for (let i = 0; i < v.length; i++) n += v[i] * v[i];
  n = Math.sqrt(n) || 1;
  const out = new Float32Array(v.length);
  for (let i = 0; i < v.length; i++) out[i] = v[i] / n;
  return out;
}

export function meanVector(vs) {
  const out = new Float32Array(vs[0].length);
  for (const v of vs) for (let i = 0; i < out.length; i++) out[i] += v[i];
  for (let i = 0; i < out.length; i++) out[i] /= vs.length;
  return out;
}

// Mean z-score per metadata group, with a standard error so that small groups
// aren't over-read. `groups[i]` is the label of item i; `z` the values.
export function groupSummary(groups, z, minN = 3) {
  const by = new Map();
  groups.forEach((g, i) => {
    if (g == null || g === '') return;
    if (!by.has(g)) by.set(g, []);
    by.get(g).push(z[i]);
  });
  const rows = [];
  for (const [label, vals] of by) {
    if (vals.length < minN) continue;
    const m = mean(vals);
    rows.push({ label, n: vals.length, mean: m, se: std(vals, m) / Math.sqrt(vals.length) });
  }
  return rows.sort((a, b) => b.mean - a.mean);
}

export function topK(values, k, descending = true) {
  const idx = Array.from(values, (_, i) => i);
  idx.sort((i, j) => descending ? values[j] - values[i] : values[i] - values[j]);
  return idx.slice(0, k);
}

// Deterministic PRNG so UMAP and decluttering are reproducible between runs.
export function mulberry32(seed) {
  let a = seed >>> 0;
  return function () {
    a = (a + 0x6D2B79F5) >>> 0;
    let t = a;
    t = Math.imul(t ^ (t >>> 15), t | 1);
    t ^= t + Math.imul(t ^ (t >>> 7), t | 61);
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}
