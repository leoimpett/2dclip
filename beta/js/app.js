import { getBackend, MODELS } from './clip.js';
import { ADAPTERS, LEGACY_CORPORA, loadFromAdapter, itemsFromFiles } from './sources.js';
import { getCached, putCached, clearCache, cacheCount } from './store.js';
import { Plot } from './plot.js';
import { toUnit, declutter, divergingColour, PALETTE, OTHER_COLOUR, centuryLabel } from './layout.js';
import { zscore, percentile, pearson, spearman, linfit, dot, normalise, meanVector, groupSummary, topK, mulberry32 } from './stats.js';

const $ = id => document.getElementById(id);
const esc = s => String(s ?? '').replace(/[&<>"]/g, c => ({ '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;' }[c]));
const TEMPLATES = ['{}', 'a photo of {}', 'a painting of {}', 'an artwork depicting {}'];
const THUMB = 96;

const PRESETS = [
  { name: 'Naked vs nude — Art Institute of Chicago', s: { src: 'aic', q: 'nude', x: 'naked', y: 'nude', lay: 'axes' } },
  { name: 'Naked / nude: the diagonal', s: { src: 'aic', q: 'nude', x: 'naked', y: 'nude', lay: 'diff' } },
  { name: 'Landscape: sublime vs picturesque — Cleveland', s: { src: 'cleveland', q: 'landscape', x: 'sublime', y: 'picturesque', lay: 'axes' } },
  { name: 'Goya: serene vs violent — Wikimedia Commons', s: { src: 'commons', q: 'Category:Paintings by Francisco Goya', x: 'serene', y: 'violent', lay: 'axes' } },
  { name: 'Fitzwilliam (precomputed): portrait vs landscape', s: { src: 'legacy:0', x: 'portrait', y: 'landscape', lay: 'axes' } },
  { name: 'ImageNet (training-set data): beautiful vs ugly', s: { src: 'legacy:2', x: 'beautiful', y: 'ugly', lay: 'axes' } },
];

const S = {
  items: [], vecs: [], thumbs: [], corpusLabel: '', corpusParams: null,
  sims: null, vals: null, z: null, ux: null, uy: null, umap: null, warnings: [],
  selected: -1, filter: null, token: 0, plotted: false, lastTexts: null,
};

// ---------- status ----------
function status(text, p = null) {
  $('statusText').textContent = text;
  const pr = $('prog');
  pr.hidden = p == null;
  if (p != null) pr.value = p;
}
const modelStatus = (kind, got, total, done) => status(done ? `${kind} model ready` : `Downloading ${kind} model… ${total ? Math.round(100 * got / total) + '%' : ''}`, total ? got / total : null);
const backend = () => getBackend($('model').value, modelStatus);
const refreshCache = async () => { $('cacheN').textContent = await cacheCount().catch(() => 0); };

// ---------- setup ----------
const plot = new Plot($('plot'), {
  getThumb: i => S.thumbs[i],
  onHover(i, x, y) {
    const tip = $('tip');
    if (i < 0) { tip.hidden = true; return; }
    const it = S.items[i];
    tip.textContent = [it.title, it.artist, it.date].filter(Boolean).join(' — ');
    tip.hidden = false; tip.style.left = x + 12 + 'px'; tip.style.top = y + 12 + 'px';
  },
  onSelect: i => select(i),
});
plot.onResize = () => { if (S.plotted) updateLayout(false); };

$('source').innerHTML = Object.entries(ADAPTERS).filter(([k]) => k !== 'precomputed').map(([k, a]) => `<option value="${k}">${a.label}</option>`).join('')
  + `<optgroup label="Precomputed (no image embedding needed)">${LEGACY_CORPORA.map((c, i) => `<option value="legacy:${i}">${c.label}</option>`).join('')}<option value="precomputed">Precomputed embeddings (URL)</option></optgroup>`;
$('model').innerHTML = Object.entries(MODELS).map(([k, m]) => `<option value="${k}">${m.label}</option>`).join('');
$('preset').innerHTML += PRESETS.map((p, i) => `<option value="${i}">${p.name}</option>`).join('');

const legend = document.createElement('div');
legend.id = 'legend'; legend.className = 'muted';
$('colour').parentElement.after(legend);

$('tabs').addEventListener('click', e => {
  const b = e.target.closest('button'); if (!b) return;
  for (const t of document.querySelectorAll('#tabs button')) t.setAttribute('aria-selected', t === b);
  for (const p of document.querySelectorAll('.panel')) p.hidden = p.id !== 'p-' + b.dataset.tab;
});
const showTab = n => document.querySelector(`#tabs button[data-tab="${n}"]`).click();

function syncSource() {
  const s = $('source').value, a = ADAPTERS[s];
  const legacy = s.startsWith('legacy:');
  $('queryRow').hidden = legacy;
  $('queryLabel').textContent = s === 'iiif' || s === 'precomputed' ? 'URL' : 'Query';
  $('query').placeholder = a?.example || '';
  $('sourceHelp').textContent = legacy ? 'Hosted alongside the original tool; images load from the museum.' : a?.help || '';
  $('pd').parentElement.hidden = s !== 'aic';
}
$('source').addEventListener('change', syncSource);
$('template').addEventListener('change', () => { $('customTemplate').hidden = $('template').value !== 'custom'; });
$('preset').addEventListener('change', () => {
  const p = PRESETS[$('preset').value]; if (!p) return;
  applyState(p.s); loadCorpus().then(plotNow);
});
$('thumb').addEventListener('input', () => { plot.thumb = +$('thumb').value; if (S.plotted) updateLayout(false); });
$('zin').onclick = () => plot.zoomBy(1.4); $('zout').onclick = () => plot.zoomBy(1 / 1.4); $('zreset').onclick = () => plot.resetView();
$('clearCache').onclick = async () => { await clearCache(); refreshCache(); status('Embedding cache cleared.'); };

// ---------- state <-> form / URL ----------
const FIELDS = { src: 'source', q: 'query', lim: 'limit', x: 'xTerm', xv: 'xVs', y: 'yTerm', yv: 'yVs', tpl: 'template', ctpl: 'customTemplate', tf: 'transform', lay: 'layout', col: 'colour', model: 'model', fr: 'framing' };
function readState() {
  const s = {};
  for (const [k, id] of Object.entries(FIELDS)) s[k] = $(id).value;
  s.pd = $('pd').checked ? 1 : 0; s.sp = $('spread').checked ? 1 : 0; s.tr = $('trend').checked ? 1 : 0;
  return s;
}
function applyState(s) {
  for (const [k, id] of Object.entries(FIELDS)) if (s[k] != null) $(id).value = s[k];
  if (s.pd != null) $('pd').checked = !!s.pd;
  if (s.sp != null) $('spread').checked = !!s.sp;
  if (s.tr != null) $('trend').checked = !!s.tr;
  syncSource(); $('template').dispatchEvent(new Event('change'));
}
const hashLink = () => location.href.split('#')[0] + '#s=' + btoa(unescape(encodeURIComponent(JSON.stringify(readState()))));
$('copyLink').onclick = async () => {
  const l = hashLink(); history.replaceState(null, '', l);
  try { await navigator.clipboard.writeText(l); status('Link copied.'); } catch { status('Link is in the address bar.'); }
};

// ---------- corpus loading ----------
async function pool(n, size, fn, token) {
  let next = 0;
  await Promise.all(Array.from({ length: size }, async () => {
    while (next < n && token === S.token) { const i = next++; await fn(i); }
  }));
}

function makeThumb(src, w, h) {
  const sc = Math.min(1, THUMB / Math.max(w, h));
  const c = document.createElement('canvas');
  c.width = Math.max(1, Math.round(w * sc)); c.height = Math.max(1, Math.round(h * sc));
  c.getContext('2d').drawImage(src, 0, 0, c.width, c.height);
  return c;
}
const canvasBlob = c => new Promise(r => c.toBlob(r, 'image/jpeg', 0.8));

// Display-only thumbnail without CORS (a tainted canvas can be drawn from but not read)
function loadPlain(url) {
  return new Promise(res => {
    const im = new Image(); im.referrerPolicy = 'no-referrer';
    im.onload = () => res(makeThumb(im, im.naturalWidth, im.naturalHeight));
    im.onerror = () => res(null);
    im.src = url;
  });
}

async function loadCorpus() {
  const token = ++S.token;
  const src = $('source').value, limit = +$('limit').value || 300;
  S.items = []; S.vecs = []; S.thumbs = []; S.plotted = false; S.umap = null; S.warnings = []; select(-1);
  try {
    let items, label;
    if (src.startsWith('legacy:')) {
      const c = LEGACY_CORPORA[+src.slice(7)];
      status(`Downloading ${c.label}…`);
      items = await loadFromAdapter('precomputed', { url: c.url, label: c.label }, { onProgress: status });
      label = c.label; S.corpusParams = { url: c.url };
    } else {
      const q = $('query').value.trim() || ADAPTERS[src].example;
      const params = src === 'precomputed' ? { url: q } : src === 'iiif' ? { url: q } : { query: q, publicDomain: $('pd').checked };
      status(`Querying ${ADAPTERS[src].label}…`);
      items = await loadFromAdapter(src, params, { limit, onProgress: status });
      label = `${ADAPTERS[src].label}: ${q}`; S.corpusParams = params;
    }
    if (items.length > limit && items.some(i => i.vec)) {
      const r = mulberry32(7);
      items = items.map(v => [r(), v]).sort((a, b) => a[0] - b[0]).slice(0, limit).map(v => v[1]);
    }
    S.corpusLabel = label;
    await embedItems(items, token);
  } catch (e) {
    console.error(e); status('Could not load: ' + e.message);
  }
}

async function loadLocal(files) {
  const token = ++S.token;
  S.corpusLabel = 'Local files'; S.corpusParams = { local: true }; S.plotted = false; S.umap = null; S.warnings = []; select(-1);
  const items = itemsFromFiles(files);
  if (!items.length) { status('No images found.'); return; }
  await embedItems(items, token);
  plotNow();
}

async function embedItems(items, token) {
  const n = items.length, vecs = new Array(n), thumbs = new Array(n), failed = new Set();
  S.items = items; S.vecs = vecs; S.thumbs = thumbs;
  const model = $('model').value, framing = $('framing').value;
  let done = 0, hits = 0;
  const tick = () => status(`Embedding images… ${done}/${n}${hits ? ` (${hits} cached)` : ''}`, done / n);
  tick();
  await pool(n, 6, async i => {
    const it = items[i];
    try {
      if (it.vec) {
        vecs[i] = Float32Array.from(it.vec);
        // thumbnails in the background; vectors are all we need to plot
        loadPlain(it.url).then(t => { thumbs[i] = t; plot.invalidate(); });
        return;
      }
      const key = `${model}|${framing}|${it.id}`;
      const c = it.blob ? null : await getCached(key).catch(() => null);
      if (c) {
        vecs[i] = c.vec; hits++;
        createImageBitmap(c.thumb).then(b => { thumbs[i] = b; plot.invalidate(); });
        return;
      }
      let blob = it.blob;
      if (!blob) {
        const r = await fetch(it.url, { mode: 'cors' });
        if (!r.ok) throw new Error('HTTP ' + r.status);
        blob = await r.blob();
      }
      const bmp = await createImageBitmap(blob);
      const v = await backend().embedImage(bmp, framing);
      vecs[i] = Float32Array.from(v);
      const t = makeThumb(bmp, bmp.width, bmp.height);
      thumbs[i] = t; bmp.close?.(); plot.invalidate();
      if (!it.blob) putCached(key, { vec: vecs[i], thumb: await canvasBlob(t) }).catch(() => {});
    } catch (e) {
      failed.add(i);
      if (!/HTTP|Failed to fetch|NetworkError/i.test(e.message) || failed.size < 3) console.warn(it.url || it.title, e.message);
    } finally { done++; if (done % 5 === 0 || done === n) tick(); }
  }, token);
  if (token !== S.token) return;
  if (failed.size) {
    const keep = items.map((_, i) => i).filter(i => !failed.has(i));
    S.warnings.push(`${failed.size} of ${n} images could not be fetched or embedded (often a CORS restriction) and were skipped.`);
    S.items = keep.map(i => items[i]); S.vecs = keep.map(i => vecs[i]); S.thumbs = keep.map(i => thumbs[i]);
  }
  refreshCache();
  status(`${S.items.length} images ready.${failed.size ? ' ' + S.warnings.at(-1) : ''}`);
}

// ---------- scoring ----------
const currentTemplate = () => $('template').value === 'custom' ? $('customTemplate').value : $('template').value;
const applyTemplate = (tpl, term) => tpl.includes('{}') ? tpl.replace('{}', term) : `${tpl} ${term}`;

async function conceptVector(term, tpl) {
  const parts = term.split('|').map(s => s.trim()).filter(Boolean);
  if (!parts.length) return null;
  const b = backend();
  const vs = [];
  for (const p of parts) vs.push(await b.embedText(applyTemplate(tpl, p)));
  return normalise(meanVector(vs));
}

async function simsFor(term, vs, tpl) {
  const a = await conceptVector(term, tpl);
  if (!a) throw new Error('Enter a concept for each axis.');
  const b = vs.trim() ? await conceptVector(vs, tpl) : null;
  return S.vecs.map(v => dot(v, a) - (b ? dot(v, b) : 0));
}

async function plotNow() {
  if (!S.items.length) { status('Load a corpus first.'); return; }
  try {
    status('Embedding concepts…');
    const tpl = currentTemplate();
    const sx = await simsFor($('xTerm').value, $('xVs').value, tpl);
    const sy = await simsFor($('yTerm').value, $('yVs').value, tpl);
    S.sims = { x: sx, y: sy }; S.z = { x: zscore(sx), y: zscore(sy) };
    S.plotted = true; $('empty').hidden = true;
    await updateLayout(true);
    renderAnalysis(); updateLegend();
    status(`${S.items.length} images plotted.`);
    history.replaceState(null, '', hashLink());
  } catch (e) { console.error(e); status(e.message); }
}
$('plotBtn').onclick = plotNow;
$('loadBtn').onclick = async () => { await loadCorpus(); if (S.items.length) plotNow(); };

function transformed(s, z) {
  const t = $('transform').value;
  return t === 'raw' ? s : t === 'z' ? z : percentile(s);
}
const fmtTick = (lo, hi) => {
  const t = $('transform').value;
  return u => { const v = lo + (u - 0.04) / 0.92 * (hi - lo); return t === 'raw' ? v.toFixed(3) : t === 'z' ? v.toFixed(1) : Math.round(v * 100) + '%'; };
};
const label = (term, vs) => (vs.trim() ? `${term.trim()} (vs ${vs.trim()})` : term.trim());

async function computeUmap() {
  if (S.umap) return S.umap;
  const UM = window.UMAP;
  if (!UM) throw new Error('UMAP library failed to load.');
  status('Reducing to 2D (UMAP)…', 0);
  const u = new UM({ minDist: 0.1, nEpochs: 300, nNeighbors: Math.min(15, Math.max(2, S.vecs.length - 1)), random: mulberry32(1) });
  const out = await u.fitAsync(S.vecs.map(v => Array.from(v)), e => { $('prog').value = e / 300; });
  S.umap = { x: toUnit(out.map(p => p[0])).unit, y: toUnit(out.map(p => p[1])).unit };
  status('Ready.');
  return S.umap;
}

async function updateLayout(animate = true) {
  if (!S.plotted) return;
  const lay = $('layout').value, a = {};
  let ux, uy;
  const xt = $('xTerm').value, yt = $('yTerm').value;
  if (lay === 'umap') {
    const m = await computeUmap(); ux = m.x; uy = m.y;
    Object.assign(a, { xLabel: 'visual similarity (UMAP 1)', yLabel: 'visual similarity (UMAP 2)', xTick: () => '', yTick: () => '', trend: null });
  } else if (lay === 'diff') {
    const k = Math.SQRT1_2, n = S.items.length;
    const u = new Float64Array(n), v = new Float64Array(n);
    for (let i = 0; i < n; i++) { u[i] = (S.z.x[i] + S.z.y[i]) * k; v[i] = (S.z.y[i] - S.z.x[i]) * k; }
    const U = toUnit(u), V = toUnit(v);
    ux = U.unit; uy = V.unit;
    const f = (lo, hi) => w => (lo + (w - 0.04) / 0.92 * (hi - lo)).toFixed(1);
    Object.assign(a, { xLabel: `both “${xt}” and “${yt}”`, yLabel: `“${yt}” more than “${xt}”`, xTick: f(U.lo, U.hi), yTick: f(V.lo, V.hi) });
  } else {
    const X = toUnit(transformed(S.sims.x, S.z.x)), Y = toUnit(transformed(S.sims.y, S.z.y));
    ux = X.unit; uy = Y.unit;
    Object.assign(a, { xLabel: label(xt, $('xVs').value), yLabel: label(yt, $('yVs').value), xTick: fmtTick(X.lo, X.hi), yTick: fmtTick(Y.lo, Y.hi) });
  }
  S.ux = ux; S.uy = uy;
  a.trend = null;
  if ($('trend').checked && lay === 'axes') {
    const f = linfit(Array.from(ux), Array.from(uy));
    a.trend = [0, f.intercept, 1, f.slope + f.intercept];
  }
  plot.thumb = +$('thumb').value;
  let px = ux, py = uy;
  if ($('spread').checked) {
    const r = plot.thumb / 2 / plot.plotW;
    ({ x: px, y: py } = declutter(ux, uy, r, 50));
  }
  plot.setAxes(a);
  plot.setPositions(px, py, ux, uy, animate);
  applyStyle();
}

function groupOf(i, field) {
  const it = S.items[i];
  return field === 'century' ? centuryLabel(it.year) : it[field] || '';
}
let colourMap = null;
function applyStyle() {
  const mode = $('colour').value, n = S.items.length;
  let cols = null; colourMap = null;
  if (mode === 'x' || mode === 'y') {
    const z = S.z[mode]; cols = Array.from(z, v => divergingColour(0.5 + v / 5));
  } else if (mode !== 'none') {
    const counts = new Map();
    for (let i = 0; i < n; i++) { const g = groupOf(i, mode); if (g) counts.set(g, (counts.get(g) || 0) + 1); }
    const top = [...counts].sort((a, b) => b[1] - a[1]).slice(0, PALETTE.length).map(e => e[0]);
    colourMap = top.map((g, k) => [g, PALETTE[k]]);
    cols = Array.from({ length: n }, (_, i) => { const k = top.indexOf(groupOf(i, mode)); return k < 0 ? OTHER_COLOUR : PALETTE[k]; });
  }
  let dim = null;
  if (S.filter) dim = Array.from({ length: n }, (_, i) => groupOf(i, S.filter.field) !== S.filter.value);
  plot.setStyle({ colours: cols, dim, selected: S.selected });
  updateLegend(); renderFilter();
}
function updateLegend() {
  const mode = $('colour').value;
  legend.innerHTML = colourMap ? colourMap.map(([g, c]) => `<span style="color:${c}">■</span> ${esc(g)}`).join('<br>') : mode === 'x' || mode === 'y' ? 'blue = low, red = high (z-score)' : '';
}
function renderFilter() {
  const f = $('filterBar');
  f.hidden = !S.filter;
  if (S.filter) { f.innerHTML = `${esc(S.filter.field)}: <b>${esc(S.filter.value)}</b> <button id="clr" aria-label="Clear filter">✕</button>`; $('clr').onclick = () => { S.filter = null; applyStyle(); }; }
}
for (const id of ['layout']) $(id).addEventListener('change', () => updateLayout(true));
for (const id of ['spread', 'trend', 'transform']) $(id).addEventListener('change', () => updateLayout(true));
$('colour').addEventListener('change', applyStyle);

// ---------- selection card ----------
const thumbCanvas = (i, size) => {
  const c = document.createElement('canvas'); c.width = c.height = size;
  const g = c.getContext('2d'), b = S.thumbs[i];
  g.fillStyle = '#ccc'; g.fillRect(0, 0, size, size);
  if (b) { const s = Math.max(size / b.width, size / b.height); g.drawImage(b, (size - b.width * s) / 2, (size - b.height * s) / 2, b.width * s, b.height * s); }
  c.style.cursor = 'pointer'; c.title = S.items[i].title; c.onclick = () => { select(i); plot.focus(i); };
  return c;
};

function select(i) {
  S.selected = i; plot.setStyle({ selected: i });
  const card = $('card');
  if (i < 0 || !S.items[i]) { card.hidden = true; return; }
  const it = S.items[i], v = S.vecs[i];
  const src = it.blob ? URL.createObjectURL(it.blob) : it.url;
  const sc = S.plotted ? ['x', 'y'].map(k => {
    const pc = Math.round(100 * S.z[k].filter(z => z <= S.z[k][i]).length / S.z[k].length);
    return `${esc(k === 'x' ? $('xTerm').value : $('yTerm').value)}: z = ${S.z[k][i].toFixed(2)} (${pc}th percentile)`;
  }).join('<br>') : '';
  const nn = topK(S.vecs.map(w => dot(v, w)), 9).filter(j => j !== i).slice(0, 8);
  card.innerHTML = `<button class="x" aria-label="Close">✕</button><img src="${esc(src)}" alt="${esc(it.title)}" referrerpolicy="no-referrer">
    <h3>${esc(it.title)}</h3><div>${[it.artist, it.date].filter(Boolean).map(esc).join(', ')}</div>
    <div class="muted">${[it.classification, it.medium, it.culture].filter(Boolean).map(esc).join(' · ')}</div>
    ${it.link ? `<div><a href="${esc(it.link)}" target="_blank" rel="noopener">source record</a></div>` : ''}
    <p>${sc}</p><b>Visually nearest</b><div class="nn"></div>
    <b>Probe a word</b><input type="text" id="probe" placeholder="e.g. innocence, then Enter"><div id="probeOut" class="muted"></div>`;
  card.hidden = false;
  card.querySelector('.x').onclick = () => select(-1);
  const box = card.querySelector('.nn'); nn.forEach(j => box.append(thumbCanvas(j, 52)));
  $('probe').onkeydown = async e => {
    if (e.key !== 'Enter') return;
    const term = e.target.value.trim(); if (!term) return;
    try {
      const t = await conceptVector(term, currentTemplate());
      const all = S.vecs.map(w => dot(w, t)), z = zscore(all);
      $('probeOut').textContent = `cosine ${all[i].toFixed(3)}, z = ${z[i].toFixed(2)} within this corpus`;
    } catch (err) { $('probeOut').textContent = err.message; }
  };
}

// ---------- analysis ----------
function renderAnalysis() {
  $('analysisEmpty').hidden = true;
  const r = pearson(S.sims.x, S.sims.y), rho = spearman(S.sims.x, S.sims.y);
  const xt = $('xTerm').value, yt = $('yTerm').value;
  const el = $('analysis');
  el.innerHTML = `
    <h3>Axis entanglement</h3>
    <p>“${esc(xt)}” and “${esc(yt)}”: Pearson r = <b>${r.toFixed(2)}</b>, Spearman ρ = <b>${rho.toFixed(2)}</b>. ${Math.abs(rho) > 0.7 ? 'These axes largely measure the same thing in CLIP; try the diagonal layout.' : 'The axes carry distinct information here.'}</p>
    <h3>Prompt sensitivity</h3>
    <button id="runSens">Compare templates</button><div id="sens"></div>
    <h3>Groups</h3>
    <label>Group by <select id="gfield"><option>classification</option><option>medium</option><option>culture</option><option>century</option><option>artist</option><option>department</option><option>source</option></select></label>
    <div id="groups"></div>
    <h3>Extremes</h3><div id="extremes"></div>`;
  $('runSens').onclick = runSensitivity;
  $('gfield').onchange = renderGroups; renderGroups();
  const ex = $('extremes');
  for (const [k, t] of [['x', xt], ['y', yt]]) for (const [dir, name] of [[true, 'most'], [false, 'least']]) {
    const h = document.createElement('div'); h.textContent = `${name} “${t}”`; h.className = 'muted'; ex.append(h);
    const g = document.createElement('div'); g.className = 'gal';
    topK(S.sims[k], 8, dir).forEach(i => g.append(thumbCanvas(i, 56))); ex.append(g);
  }
}

function renderGroups() {
  const field = $('gfield').value, g = S.items.map((_, i) => groupOf(i, field));
  const xr = groupSummary(g, S.z.x), yr = new Map(groupSummary(g, S.z.y).map(r => [r.label, r]));
  if (!xr.length) { $('groups').innerHTML = '<p class="muted">No groups with at least 3 items.</p>'; return; }
  $('groups').innerHTML = `<table><tr><th>${field}</th><th class="n">n</th><th class="n">${esc($('xTerm').value)} z±se</th><th class="n">${esc($('yTerm').value)} z</th></tr>${xr.slice(0, 40).map(r => `<tr class="click" data-v="${esc(r.label)}"><td>${esc(r.label)}</td><td class="n">${r.n}</td><td class="n">${r.mean.toFixed(2)} ± ${r.se.toFixed(2)}</td><td class="n">${yr.get(r.label)?.mean.toFixed(2) ?? ''}</td></tr>`).join('')}</table><small>Click a row to isolate it on the map. ± is a standard error: small groups are noisy.</small>`;
  for (const tr of $('groups').querySelectorAll('tr.click')) tr.onclick = () => { S.filter = { field, value: tr.dataset.v }; applyStyle(); };
}

async function runSensitivity() {
  $('sens').textContent = 'Embedding templates…';
  const rows = [];
  for (const tpl of TEMPLATES) {
    const sx = await simsFor($('xTerm').value, $('xVs').value, tpl), sy = await simsFor($('yTerm').value, $('yVs').value, tpl);
    rows.push(`<tr><td>${esc(tpl)}</td><td class="n">${spearman(S.sims.x, sx).toFixed(2)}</td><td class="n">${spearman(S.sims.y, sy).toFixed(2)}</td></tr>`);
  }
  $('sens').innerHTML = `<table><tr><th>template</th><th class="n">ρ (X)</th><th class="n">ρ (Y)</th></tr>${rows.join('')}</table><small>Rank agreement with the current plot. Low values mean the “concept” depends on phrasing.</small>`;
}

// ---------- export ----------
const download = (name, data, type) => {
  const a = document.createElement('a'); a.href = URL.createObjectURL(new Blob([data], { type })); a.download = name; a.click();
  setTimeout(() => URL.revokeObjectURL(a.href), 2000);
};
const need = () => { if (!S.plotted) { status('Plot something first.'); return false; } return true; };
$('dlRecord').onclick = () => {
  if (!need()) return;
  const st = readState();
  download('2dclip-record.json', JSON.stringify({
    tool: '2DCLIP beta', date: new Date().toISOString(), url: hashLink(),
    model: { key: st.model, label: MODELS[st.model].label, note: 'CLIP ViT-B/32 ONNX export (rocca/openai-clip-js); training data undisclosed' },
    preprocessing: { framing: st.fr, size: 224, normalisation: 'CLIP mean/std' },
    corpus: { label: S.corpusLabel, params: S.corpusParams, count: S.items.length },
    prompts: { template: currentTemplate(), x: { term: st.x, versus: st.xv }, y: { term: st.y, versus: st.yv } },
    view: { layout: st.lay, transform: st.tf },
    statistics: { pearson: pearson(S.sims.x, S.sims.y), spearman: spearman(S.sims.x, S.sims.y) },
    warnings: S.warnings,
    items: S.items.map((it, i) => ({ id: it.id, title: it.title, artist: it.artist, date: it.date, link: it.link, simX: S.sims.x[i], simY: S.sims.y[i], zX: S.z.x[i], zY: S.z.y[i] })),
  }, null, 1), 'application/json');
};
$('dlCsv').onclick = () => {
  if (!need()) return;
  const q = s => `"${String(s ?? '').replace(/"/g, '""')}"`;
  const rows = [['id', 'title', 'artist', 'date', 'classification', 'medium', 'culture', 'link', 'sim_x', 'sim_y', 'z_x', 'z_y'].join(',')]
    .concat(S.items.map((it, i) => [it.id, it.title, it.artist, it.date, it.classification, it.medium, it.culture, it.link].map(q).concat([S.sims.x[i], S.sims.y[i], S.z.x[i], S.z.y[i]].map(v => v.toFixed(5))).join(',')));
  download('2dclip-scores.csv', rows.join('\n'), 'text/csv');
};
$('dlPng').onclick = () => {
  try { const a = document.createElement('a'); a.href = plot.snapshot(); a.download = '2dclip.png'; a.click(); }
  catch { status('The browser blocked PNG export because some thumbnails came from servers without CORS.'); }
};
$('dlEmb').onclick = () => {
  if (!S.items.length) { status('Load a corpus first.'); return; }
  const out = {}; let skipped = 0;
  S.items.forEach((it, i) => {
    if (!it.url) { skipped++; return; }
    out[it.url] = { embeddings: Array.from(S.vecs[i], v => +v.toFixed(5)), metadata: { catalog: it.link, title: it.title, artist: it.artist, date: it.date, year: it.year, classification: it.classification, medium: it.medium, culture: it.culture } };
  });
  download('2dclip-embeddings.json', JSON.stringify(out), 'application/json');
  status(skipped ? `${skipped} local files omitted (no public URL).` : 'Embeddings exported.');
};

// ---------- drag/drop & local ----------
$('folder').onchange = e => loadLocal(e.target.files);
$('files').onchange = e => loadLocal(e.target.files);
$('stage').addEventListener('dragover', e => e.preventDefault());
$('stage').addEventListener('drop', e => { e.preventDefault(); if (e.dataTransfer.files.length) loadLocal(e.dataTransfer.files); });

// ---------- init ----------
syncSource(); refreshCache();
$('query').value = ADAPTERS.aic.example;
const m = location.hash.match(/#s=(.+)/);
if (m) {
  try {
    applyState(JSON.parse(decodeURIComponent(escape(atob(m[1])))));
    loadCorpus().then(() => S.items.length && plotNow());
  } catch (e) { console.warn('Bad link state', e); }
}
window.__app = { S, plot, loadCorpus, plotNow, select };
void showTab;
