import assert from 'node:assert/strict';
import test from 'node:test';
import { ClipTokenizer } from '../js/tokenizer.js';
import { pearson, spearman, ranks, groupSummary, zscore, linfit } from '../js/stats.js';
import { declutter, toUnit, centuryLabel } from '../js/layout.js';
import { parseYear, iiifCanvasItems, iiifFirstImage, iiifLabel } from '../js/sources.js';

test('tokenizer matches reference CLIP token ids', () => {
  const t = new ClipTokenizer();
  assert.deepEqual(t.encodeForClip('a photo of a cat').slice(0, 7), [49406, 320, 1125, 539, 320, 2368, 49407]);
  assert.equal(t.encodeForClip('x').length, 77);
  assert.deepEqual(t.encodeForClip('Naked  ').slice(0, 3), t.encodeForClip('naked').slice(0, 3));
});

test('rank statistics', () => {
  assert.deepEqual([...ranks([10, 30, 20, 20])], [0, 3, 1.5, 1.5]);
  assert.ok(Math.abs(pearson([1, 2, 3, 4], [2, 4, 6, 8]) - 1) < 1e-12);
  assert.ok(Math.abs(spearman([1, 2, 3, 4], [1, 8, 27, 64]) - 1) < 1e-12);
  assert.ok(Math.abs(spearman([1, 2, 3, 4], [4, 3, 2, 1]) + 1) < 1e-12);
  const z = zscore([1, 2, 3]);
  assert.ok(Math.abs(z[0] + 1) < 1e-12);
  const f = linfit([0, 1, 2], [1, 3, 5]);
  assert.ok(Math.abs(f.slope - 2) < 1e-12 && Math.abs(f.intercept - 1) < 1e-12);
});

test('group summary drops small groups and sorts by mean', () => {
  const rows = groupSummary(['a', 'a', 'a', 'b', 'b', 'b', 'c'], [1, 1, 1, -1, -1, -1, 5]);
  assert.deepEqual(rows.map(r => r.label), ['a', 'b']);
});

test('declutter separates stacked points but bounds displacement', () => {
  const n = 30, xs = new Float64Array(n).fill(0.5), ys = new Float64Array(n).fill(0.5), r = 0.02;
  const { x, y } = declutter(xs, ys, r, 60);
  let minD = Infinity;
  for (let i = 0; i < n; i++) {
    assert.ok(Math.hypot(x[i] - 0.5, y[i] - 0.5) <= r * 4 + 1e-9);
    for (let j = i + 1; j < n; j++) minD = Math.min(minD, Math.hypot(x[i] - x[j], y[i] - y[j]));
  }
  assert.ok(minD > 0);
  const u = toUnit([5, 10, 15]).unit;
  assert.ok(u[0] < u[1] && u[1] < u[2]);
});

test('helpers', () => {
  assert.equal(parseYear('c. 1874'), 1874);
  assert.equal(parseYear('300 BC'), -300);
  assert.equal(centuryLabel(1874), '19th c.');
  assert.equal(centuryLabel(1101), '12th c.');
  assert.equal(centuryLabel(1100), '11th c.');
});

test('IIIF v2 and v3 manifests yield image URLs', () => {
  const v2 = { '@id': 'm2', label: 'Test', sequences: [{ canvases: [{ '@id': 'c1', label: 'p1', images: [{ resource: { service: { '@id': 'https://x/iiif/abc/' } } }] }] }] };
  assert.equal(iiifCanvasItems(v2)[0].url, 'https://x/iiif/abc/full/400,/0/default.jpg');
  const v3 = { id: 'm3', label: { en: ['Hi'] }, items: [{ id: 'c1', label: { none: ['p'] }, items: [{ items: [{ body: { id: 'https://x/full.jpg', service: [{ id: 'https://y/iiif/z', type: 'ImageService3' }] } }] }] }] };
  assert.equal(iiifFirstImage(v3), 'https://y/iiif/z/full/400,/0/default.jpg');
  assert.equal(iiifLabel(v3.label), 'Hi');
});
