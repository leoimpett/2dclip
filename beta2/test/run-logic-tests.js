// ============================================================================
// Node test suite for the pure logic in features/clip-hub.js.
// Run with:  node test/run-logic-tests.js
// Exits non-zero on any failure.
// ============================================================================
const assert = require('assert');

// Provide a `window` global so the hub attaches to it (it uses `window.CLIP`).
global.window = global;

require('../features/clip-hub.js');
const CLIP = global.CLIP;

const mock = require('./mock-data.js');

let passed = 0;
let failed = 0;
function test(name, fn) {
  try {
    fn();
    passed++;
    console.log('  ok  - ' + name);
  } catch (e) {
    failed++;
    console.log('  FAIL- ' + name + ': ' + e.message);
  }
}

// --- cosine similarity ---
test('cosineSimilarity of identical vectors is ~1', () => {
  assert.ok(Math.abs(CLIP.cosineSimilarity([1, 2, 3], [1, 2, 3]) - 1) < 1e-9);
});
test('cosineSimilarity of orthogonal vectors is ~0', () => {
  assert.ok(Math.abs(CLIP.cosineSimilarity([1, 0], [0, 1])) < 1e-9);
});
test('cosineSimilarity of opposite vectors is ~-1', () => {
  assert.ok(Math.abs(CLIP.cosineSimilarity([1, 0], [-1, 0]) + 1) < 1e-9);
});
test('cosineSimilarity ignores magnitude', () => {
  assert.ok(Math.abs(CLIP.cosineSimilarity([1, 2, 3], [2, 4, 6]) - 1) < 1e-9);
});

// --- concept scores ---
test('computeConceptScores: one score per concept per image', () => {
  const scores = CLIP.computeConceptScores(mock.embeddings, mock.concepts.map(c => c.embedding));
  const p = Object.keys(scores)[0];
  assert.strictEqual(scores[p].length, mock.concepts.length);
  assert.strictEqual(Object.keys(scores).length, Object.keys(mock.embeddings).length);
});
test('computeConceptScores: concept k is high on cluster k images', () => {
  const scores = CLIP.computeConceptScores(mock.embeddings, mock.concepts.map(c => c.embedding));
  // img_0000..img_0059 belong to cluster 0 -> concept 0 should be their highest score
  const cluster0 = mock.images.slice(0, 60);
  let allHigh = true;
  for (const path of cluster0) {
    const row = scores[path];
    const maxIdx = row.indexOf(Math.max(...row));
    if (maxIdx !== 0) { allHigh = false; break; }
  }
  assert.ok(allHigh, 'expected concept 0 to be the max for cluster-0 images');
});

// --- k-means ---
test('kMeans returns k labels for every point', () => {
  const points = Object.values(mock.embeddings);
  const res = CLIP.kMeans(points, 5, { distance: 'cosine', seed: 1 });
  assert.strictEqual(res.labels.length, points.length);
  assert.strictEqual(res.centroids.length, 5);
});
test('kMeans finds the intended 5 clusters (cosine, high purity)', () => {
  const points = Object.values(mock.embeddings);
  const res = CLIP.kMeans(points, 5, { distance: 'cosine', seed: 1 });
  const groups = {};
  res.labels.forEach((l, idx) => { (groups[l] = groups[l] || []).push(idx); });
  assert.strictEqual(Object.keys(groups).length, 5, 'expected 5 non-empty clusters');
  // true cluster of point i = floor(i / 60)
  let pure = 0;
  for (const l in groups) {
    const trueClusters = new Set();
    groups[l].forEach(idx => trueClusters.add(Math.floor(idx / mock.perCluster)));
    if (trueClusters.size === 1) pure++;
  }
  assert.ok(pure >= 4, 'expected >=4 pure clusters, got ' + pure);
});
test('kMeans is deterministic for a given seed', () => {
  const points = Object.values(mock.embeddings);
  const a = CLIP.kMeans(points, 5, { distance: 'cosine', seed: 7 });
  const b = CLIP.kMeans(points, 5, { distance: 'cosine', seed: 7 });
  assert.deepStrictEqual(a.labels, b.labels);
});
test('kMeans euclidean works on tiny data', () => {
  const points = [[0, 0], [0.1, 0.1], [10, 10], [10.1, 9.9]];
  const res = CLIP.kMeans(points, 2, { distance: 'euclidean', seed: 1 });
  assert.strictEqual(res.labels.length, 4);
  // the two low points should share a label, the two high points share the other
  assert.notStrictEqual(res.labels[0], res.labels[2]);
  assert.strictEqual(res.labels[0], res.labels[1]);
  assert.strictEqual(res.labels[2], res.labels[3]);
});

// --- PCA ---
test('pca reduces dimensionality and keeps point count', () => {
  const points = [[1, 0], [2, 0], [3, 0], [1, 1], [2, 1], [3, 1]];
  const proj = CLIP.pca(points, 1);
  assert.strictEqual(proj.length, points.length);
  assert.strictEqual(proj[0].length, 1);
});

// --- silhouette ---
test('silhouette is high for well-separated 2D clusters', () => {
  const points = [[0, 0], [0.1, 0.1], [0.2, 0.05], [10, 10], [10.1, 10.1], [9.9, 10.2]];
  const labels = [0, 0, 0, 1, 1, 1];
  const s = CLIP.silhouette(points, labels);
  assert.ok(s > 0.5, 'expected high silhouette, got ' + s);
});
test('silhouette is lower for interleaved clusters than separated ones', () => {
  const sep = [[0, 0], [0, 1], [1, 0], [10, 10], [10, 11], [11, 10]];
  const sepLabels = [0, 0, 0, 1, 1, 1];
  const over = [[0, 0], [1, 1], [2, 2], [1, 1], [2, 2], [3, 3]];
  const overLabels = [0, 0, 0, 1, 1, 1];
  const sSep = CLIP.silhouette(sep, sepLabels);
  const sOv = CLIP.silhouette(over, overLabels);
  assert.ok(sSep > sOv, 'expected separated (' + sSep + ') > interleaved (' + sOv + ')');
});
test('silhouette is null with a single cluster', () => {
  assert.strictEqual(CLIP.silhouette([[0, 0], [0.1, 0.1]], [0, 0]), null);
});
test('silhouette subsampling does not error and is bounded', () => {
  const points = [];
  for (let i = 0; i < 1000; i++) points.push([i % 2 ? 10 : 0, i / 100]);
  const labels = points.map(p => p[0] === 10 ? 1 : 0);
  const s = CLIP.silhouette(points, labels, 200);
  assert.ok(typeof s === 'number' && s >= -1 && s <= 1);
});

// --- brush selection ---
test('brushSelect picks points inside the rectangle', () => {
  const points = [{ x: 0, y: 0 }, { x: 1, y: 1 }, { x: 5, y: 5 }, { x: 2, y: 2 }];
  const sel = CLIP.brushSelect(points, { x0: 0, y0: 0, x1: 3, y1: 3 });
  assert.deepStrictEqual(sel, [0, 1, 3]);
});
test('brushSelect handles empty points', () => {
  assert.deepStrictEqual(CLIP.brushSelect([], { x0: 0, y0: 0, x1: 1, y1: 1 }), []);
});

// --- CSV ---
test('toCSV produces header + one row per record', () => {
  const rows = [{ a: 1, b: 'x,y' }, { a: 2, b: 'z' }];
  const csv = CLIP.toCSV(rows, ['a', 'b']);
  const lines = csv.split('\n');
  assert.strictEqual(lines.length, 3);
  assert.strictEqual(lines[0], 'a,b');
  assert.ok(lines[1].includes('"x,y"'), 'should quote field containing a comma');
});
test('toCSV quotes fields with quotes', () => {
  const csv = CLIP.toCSV([{ a: 'say "hi"' }], ['a']);
  assert.ok(csv.includes('"say ""hi"""'));
});
test('toCSV empty input', () => {
  assert.strictEqual(CLIP.toCSV([], ['a']), '');
});

// --- JSON ---
test('toJSON round-trips', () => {
  const rows = [{ a: 1 }, { b: 2 }];
  assert.deepStrictEqual(JSON.parse(CLIP.toJSON(rows)), rows);
});

// --- Pearson correlation ---
test('pearsonCorrelation of two identical arrays is ~1', () => {
  assert.ok(Math.abs(CLIP.pearsonCorrelation([1, 2, 3, 4], [1, 2, 3, 4]) - 1) < 1e-9);
});
test('pearsonCorrelation of two mirrored arrays is ~-1', () => {
  assert.ok(Math.abs(CLIP.pearsonCorrelation([1, 2, 3, 4], [4, 3, 2, 1]) + 1) < 1e-9);
});
test('pearsonCorrelation is exactly 0 for uncorrelated inputs', () => {
  assert.ok(Math.abs(CLIP.pearsonCorrelation([-1, -1, 1, 1], [-1, 1, -1, 1])) < 1e-9);
});
test('pearsonCorrelation is invariant to affine transforms', () => {
  const x = [1, 2, 3, 4, 5];
  const yUp = x.map(v => 2 * v);        // +2x
  const yDown = x.map(v => 100 - 2 * v); // -2x + 100
  assert.ok(Math.abs(CLIP.pearsonCorrelation(x, yUp) - 1) < 1e-9);
  assert.ok(Math.abs(CLIP.pearsonCorrelation(x, yDown) + 1) < 1e-9);
});
test('pearsonCorrelation returns null for constant or too-short input', () => {
  assert.strictEqual(CLIP.pearsonCorrelation([1, 1, 1, 1], [1, 2, 3, 4]), null);
  assert.strictEqual(CLIP.pearsonCorrelation([1, 2, 3, 4], [5, 5, 5, 5]), null);
  assert.strictEqual(CLIP.pearsonCorrelation([1], [1]), null);
  assert.strictEqual(CLIP.pearsonCorrelation(null, [1, 2, 3]), null);
});

// --- deviantsFromCorrelation ---
test('deviantsFromCorrelation finds none for a perfect line', () => {
  const x = [1, 2, 3, 4, 5, 6, 7, 8];
  const y = x.map(v => 2 * v + 1); // exact line, zero residual
  assert.strictEqual(CLIP.deviantsFromCorrelation(x, y).size, 0);
});
test('deviantsFromCorrelation flags the outlier off the line', () => {
  const x = [1, 2, 3, 4, 5, 6, 7, 8, 9, 10];
  const y = [2, 4, 6, 8, 10, 12, 14, 16, 18, 30]; // last point far off the y=2x line
  const d = CLIP.deviantsFromCorrelation(x, y);
  assert.ok(d.has(9), 'expected index 9 (the outlier) to be flagged');
  assert.ok(!d.has(0), 'expected index 0 to NOT be flagged');
  assert.strictEqual(d.size, 1);
});
test('deviantsFromCorrelation respects the z threshold', () => {
  const x = [1, 2, 3, 4, 5, 6, 7, 8, 9, 10];
  const y = [2, 4, 6, 8, 10, 12, 14, 16, 18, 30];
  const dLoose = CLIP.deviantsFromCorrelation(x, y, 1.0); // flags indices 8 and 9
  const dTight = CLIP.deviantsFromCorrelation(x, y, 2.0); // flags only index 9
  assert.strictEqual(dLoose.size, 2);
  assert.strictEqual(dTight.size, 1);
  assert.ok(dTight.size < dLoose.size);
});
test('deviantsFromCorrelation returns empty set for missing or short input', () => {
  assert.strictEqual(CLIP.deviantsFromCorrelation(null, [1, 2, 3]).size, 0);
  assert.strictEqual(CLIP.deviantsFromCorrelation([1], [1]).size, 0);
  assert.strictEqual(CLIP.deviantsFromCorrelation([1, 2], [1, 2]).size, 0); // exact line
});

// --- scoresToMatrix ---
test('scoresToMatrix builds a concept-by-image matrix', () => {
  const scores = { a: [0.1, 0.9], b: [0.5, 0.2] };
  const out = CLIP.scoresToMatrix(scores, ['a', 'b']);
  assert.deepStrictEqual(out, [[0.1, 0.5], [0.9, 0.2]]);
});
test('scoresToMatrix returns null for empty or missing input', () => {
  assert.strictEqual(CLIP.scoresToMatrix({ a: [0.1] }, []), null);
  assert.strictEqual(CLIP.scoresToMatrix(null, ['a']), null);
  assert.strictEqual(CLIP.scoresToMatrix({ a: [] }, ['a']), null);
});
test('scoresToMatrix handles a path missing from the score map', () => {
  const scores = { a: [0.1, 0.9] };
  const out = CLIP.scoresToMatrix(scores, ['a', 'b']);
  assert.strictEqual(out.length, 2);          // 2 concepts
  assert.strictEqual(out[0].length, 2);       // 2 images
  assert.strictEqual(out[0][0], 0.1);
  assert.strictEqual(out[0][1], undefined);   // b has no scores
});

// --- conceptCorrelationMatrix ---
test('conceptCorrelationMatrix is symmetric with 1s on the diagonal', () => {
  const m = CLIP.conceptCorrelationMatrix([[1, 2, 3, 4], [4, 3, 2, 1], [1, 2, 3, 4]]);
  assert.strictEqual(m.length, 3);
  assert.ok(Math.abs(m[0][0] - 1) < 1e-9);
  assert.ok(Math.abs(m[1][1] - 1) < 1e-9);
  assert.ok(Math.abs(m[2][2] - 1) < 1e-9);
  for (let i = 0; i < 3; i++) for (let j = 0; j < 3; j++) {
    assert.strictEqual(m[i][j], m[j][i], 'must be symmetric at ' + i + ',' + j);
  }
});
test('conceptCorrelationMatrix matches pearsonCorrelation for a pair', () => {
  const a = [1, 2, 3, 4, 5];
  const b = [5, 4, 3, 2, 1];
  const m = CLIP.conceptCorrelationMatrix([a, b]);
  assert.ok(Math.abs(m[0][1] - CLIP.pearsonCorrelation(a, b)) < 1e-12);
  assert.ok(Math.abs(m[0][1] + 1) < 1e-9); // mirrored -> -1
});
test('conceptCorrelationMatrix marks a constant concept as null', () => {
  const m = CLIP.conceptCorrelationMatrix([[1, 2, 3, 4], [5, 5, 5, 5]]);
  assert.strictEqual(m[0][1], null);
  assert.strictEqual(m[1][0], null);
  assert.ok(Math.abs(m[0][0] - 1) < 1e-9); // non-constant -> self r = 1
  assert.strictEqual(m[1][1], null);       // constant -> self r undefined
});
test('conceptCorrelationMatrix returns [] for empty input', () => {
  assert.deepStrictEqual(CLIP.conceptCorrelationMatrix([]), []);
  assert.deepStrictEqual(CLIP.conceptCorrelationMatrix(null), []);
});

// --- correlationSummary ---
test('correlationSummary finds the strongest and weakest pairs', () => {
  const m = [[1, 0.8, -0.5], [0.8, 1, 0.2], [-0.5, 0.2, 1]];
  const s = CLIP.correlationSummary(m, ['a', 'b', 'c']);
  assert.strictEqual(s.pairs, 3);
  assert.deepStrictEqual(s.strongest, { i: 0, j: 1, r: 0.8, labelA: 'a', labelB: 'b' });
  assert.deepStrictEqual(s.weakest, { i: 0, j: 2, r: -0.5, labelA: 'a', labelB: 'c' });
});
test('correlationSummary ignores null (degenerate) pairs', () => {
  const m = [[1, null, 0.3], [null, 1, -0.7], [0.3, -0.7, 1]];
  const s = CLIP.correlationSummary(m, ['a', 'b', 'c']);
  assert.strictEqual(s.pairs, 2);
  assert.deepStrictEqual(s.strongest, { i: 0, j: 2, r: 0.3, labelA: 'a', labelB: 'c' });
  assert.deepStrictEqual(s.weakest, { i: 1, j: 2, r: -0.7, labelA: 'b', labelB: 'c' });
});
test('correlationSummary returns nulls when all pairs are degenerate', () => {
  const m = [[1, null], [null, 1]];
  const s = CLIP.correlationSummary(m, ['a', 'b']);
  assert.strictEqual(s.pairs, 0);
  assert.strictEqual(s.strongest, null);
  assert.strictEqual(s.weakest, null);
});
test('correlationSummary handles empty matrix', () => {
  const s = CLIP.correlationSummary([], ['a']);
  assert.deepStrictEqual(s, { strongest: null, weakest: null, pairs: 0 });
});

// --- scoreColor ---
test('scoreColor maps min -> blue, mid -> white, max -> red', () => {
  assert.deepStrictEqual(CLIP.scoreColor(0, 0, 1), [0, 0, 1]);
  assert.deepStrictEqual(CLIP.scoreColor(0.5, 0, 1), [1, 1, 1]);
  assert.deepStrictEqual(CLIP.scoreColor(1, 0, 1), [1, 0, 0]);
});
test('scoreColor is monotonic (higher score = redder)', () => {
  const lo = CLIP.scoreColor(0.2, 0, 1);
  const hi = CLIP.scoreColor(0.8, 0, 1);
  assert.ok(hi[0] > lo[0], 'red channel should increase');
  assert.ok(hi[2] < lo[2], 'blue channel should decrease');
});
test('scoreColor returns mid gray when min === max', () => {
  assert.deepStrictEqual(CLIP.scoreColor(0.4, 5, 5), [0.5, 0.5, 0.5]);
});
test('scoreColor clamps out-of-range scores', () => {
  assert.deepStrictEqual(CLIP.scoreColor(1.5, 0, 1), [1, 0, 0]);
  assert.deepStrictEqual(CLIP.scoreColor(-0.5, 0, 1), [0, 0, 1]);
});

console.log('\n' + passed + ' passed, ' + failed + ' failed');
process.exit(failed ? 1 : 0);
