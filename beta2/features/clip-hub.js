// ============================================================================
// 2D-CLIP feature hub  (features/clip-hub.js)
//
// Shared state + pure logic for the feature modules (concepts, selection,
// clustering, metadata, close-reading, export).
//
// BROWSER + NODE compatible:
//   * The pure-logic functions are defined unconditionally and attached to
//     window.CLIP so they can be unit-tested in Node (see test/run-logic-tests.js).
//   * Any DOM / Three.js code is guarded behind `typeof document !== 'undefined'`
//     (or `typeof THREE !== 'undefined'`) so this file never crashes in Node.
//
// Load order (in index.html): clip-three.js  ->  clip-hub.js  ->  features/*
// ============================================================================
(function (global) {
  if (typeof global === 'undefined') return;
  var CLIP = (global.CLIP = global.CLIP || {});

  // ---------------------------------------------------------------------------
  // State (shared by all feature modules)
  // ---------------------------------------------------------------------------
  CLIP.state = {
    concepts: [],            // [{label: string, embedding: number[]}]
    scores: {},              // path -> number[] (cosine sim to each concept)
    axis: [0, 1],            // which two concepts are plotted on X / Y
    clusters: null,          // {labels: {path:int}, k, centroids, distance}
    selection: new Set(),    // Set of image paths
    showOnlySelected: false,
    colorBy: null,           // null | 'cluster'
    sizeBy: null,            // null | metadata field name
    filter: null,            // {field, value} or null
    closeReading: null,      // {paths: string[]} for the close-reading panel
    scatterConcepts: null,   // [x, y] two-concept scatter (text concepts)
    scatterScores: null,     // {path: [sx, sy]} concept scores
    scatterCorrelation: null,// Pearson r between the two concept scores
    scatterDeviants: null,   // Set of paths off the diagonal
    scatterDeviantHighlight: false,
    layoutType: null,        // 'umap' | 'pca' | ... current 2D layout
    correlationConcepts: null,   // [labels] concepts used by the correlation heatmap
    correlationScores: null,     // {path: [s0, ...]} per-image concept scores
    correlationMatrix: null,     // NxN Pearson-r matrix for the heatmap
    scoreColorScores: null,      // {path: score} for the "color by concept" feature
    scoreColorLabel: null,       // label of the concept used for score coloring
    scoreColorOn: false          // whether score coloring is active
  };

  // Scene handles (populated by clip-three.js after each render).
  CLIP.scene = null;
  CLIP.renderer = null;
  CLIP.camera = null;
  CLIP.controls = null;
  CLIP.embeddings = null;    // path -> number[]
  CLIP.metadata = {};        // path -> metadata object
  CLIP.imageResults = null;  // array of {url, path, score, score2}
  CLIP.images = null;        // array of normalized {x,y,score,score2,url,path,...}

  // Registered feature modules (each has applyState(sprite) called on refresh)
  CLIP.modules = [];
  CLIP.registerModule = function (mod) {
    CLIP.modules.push(mod);
    if (CLIP.scene) mod.applyState();
  };

  // ---------------------------------------------------------------------------
  // Deterministic PRNG (mulberry32) - used so tests are reproducible
  // ---------------------------------------------------------------------------
  CLIP.rng = function (seed) {
    var s = (seed >>> 0) || 1;
    return function () {
      s |= 0; s = (s + 0x6D2B79F5) | 0;
      var t = Math.imul(s ^ (s >>> 15), 1 | s);
      t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
      return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
    };
  };

  // ---------------------------------------------------------------------------
  // Pure logic (Node-testable)
  // ---------------------------------------------------------------------------

  CLIP.cosineSimilarity = function (A, B) {
    if (!A || !B) return 0;
    var n = Math.min(A.length, B.length);
    var dot = 0, na = 0, nb = 0;
    for (var i = 0; i < n; i++) {
      dot += A[i] * B[i];
      na += A[i] * A[i];
      nb += B[i] * B[i];
    }
    var denom = Math.sqrt(na) * Math.sqrt(nb);
    return denom === 0 ? 0 : dot / denom;
  };

  // Compute cosine-similarity of every image embedding to every concept.
  // embeddings: {path: number[]}, conceptEmbeddings: number[][] (one per concept)
  // returns {path: [s0, s1, ..., s(N-1)]}
  CLIP.computeConceptScores = function (embeddings, conceptEmbeddings) {
    var out = {};
    var paths = Object.keys(embeddings);
    for (var p = 0; p < paths.length; p++) {
      var emb = embeddings[paths[p]];
      var row = [];
      for (var c = 0; c < conceptEmbeddings.length; c++) {
        row.push(CLIP.cosineSimilarity(emb, conceptEmbeddings[c]));
      }
      out[paths[p]] = row;
    }
    return out;
  };

  // Pearson correlation coefficient of two equally-long arrays.
  // Returns a number in [-1, 1] (null if inputs are missing, have <2 elements,
  // or one of the arrays is constant).
  CLIP.pearsonCorrelation = function (x, y) {
    if (!x || !y) return null;
    var n = Math.min(x.length, y.length);
    if (n < 2) return null;
    var mx = 0, my = 0;
    for (var i = 0; i < n; i++) { mx += x[i]; my += y[i]; }
    mx /= n; my /= n;
    var num = 0, dx = 0, dy = 0;
    for (var i = 0; i < n; i++) {
      var a = x[i] - mx, b = y[i] - my;
      num += a * b; dx += a * a; dy += b * b;
    }
    var denom = Math.sqrt(dx) * Math.sqrt(dy);
    return denom === 0 ? null : num / denom;
  };

  // ---------------------------------------------------------------------------
  // Concept-correlation helpers (used by features/correlation.js)
  // ---------------------------------------------------------------------------

  // Convert a per-image score map (path -> [s0, s1, ..., sN-1]) into a
  // concept-by-image matrix: out[c][i] = score of concept c for the i-th path
  // in `paths`. Returns null when there are no paths or no scores.
  CLIP.scoresToMatrix = function (scores, paths) {
    if (!scores || !paths || !paths.length) return null;
    var nC = 0;
    for (var i = 0; i < paths.length; i++) {
      if (scores[paths[i]] && scores[paths[i]].length > nC) nC = scores[paths[i]].length;
    }
    if (nC === 0) return null;
    var out = [];
    for (var c = 0; c < nC; c++) out.push(new Array(paths.length));
    for (var i = 0; i < paths.length; i++) {
      var row = scores[paths[i]];
      if (!row) continue;
      for (var c = 0; c < row.length; c++) out[c][i] = row[c];
    }
    return out;
  };

  // NxN Pearson-correlation matrix over the concepts in `scoresByConcept`
  // (scoresByConcept[c][i] = score of concept c for image i). M[c1][c2] is the
  // Pearson r between concepts c1 and c2, or null when either concept is
  // degenerate (missing, <2 images, or constant). The matrix is symmetric.
  CLIP.conceptCorrelationMatrix = function (scoresByConcept) {
    if (!scoresByConcept || !scoresByConcept.length) return [];
    var n = scoresByConcept.length;
    var m = [];
    for (var c = 0; c < n; c++) m.push(new Array(n).fill(null));
    for (var c1 = 0; c1 < n; c1++) {
      for (var c2 = c1; c2 < n; c2++) {
        var r = CLIP.pearsonCorrelation(scoresByConcept[c1], scoresByConcept[c2]);
        m[c1][c2] = r;
        m[c2][c1] = r;
      }
    }
    return m;
  };

  // Summary of a correlation matrix: the strongest (+) and weakest (−)
  // correlated pairs, ignoring the diagonal and nulls. Returns
  // { strongest: {i, j, r, labelA, labelB} | null, weakest: {...} | null, pairs: n }.
  CLIP.correlationSummary = function (matrix, labels) {
    if (!matrix || !matrix.length) return { strongest: null, weakest: null, pairs: 0 };
    var n = matrix.length;
    var strongest = null;
    var weakest = null;
    var pairs = 0;
    for (var i = 0; i < n; i++) {
      for (var j = i + 1; j < n; j++) {
        var r = matrix[i][j];
        if (r === null || r === undefined || isNaN(r)) continue;
        pairs++;
        if (strongest === null || r > strongest.r) {
          strongest = { i: i, j: j, r: r, labelA: labels ? labels[i] : null, labelB: labels ? labels[j] : null };
        }
        if (weakest === null || r < weakest.r) {
          weakest = { i: i, j: j, r: r, labelA: labels ? labels[i] : null, labelB: labels ? labels[j] : null };
        }
      }
    }
    return { strongest: strongest, weakest: weakest, pairs: pairs };
  };

  // Map a single score to an RGB color on a blue (low) → white (mid) → red
  // (high) scale. `score` is clamped to [min, max]; when min === max it returns
  // mid gray. Returns [r, g, b] each in the range 0..1.
  CLIP.scoreColor = function (score, min, max) {
    if (min === max) return [0.5, 0.5, 0.5];
    var t = (score - min) / (max - min);
    if (t < 0) t = 0;
    if (t > 1) t = 1;
    if (t <= 0.5) {
      var a = t / 0.5; // 0..1: blue -> white
      return [a, a, 1];
    } else {
      var b = (t - 0.5) / 0.5; // 0..1: white -> red
      return [1, 1 - b, 1 - b];
    }
  };

  // Indices that are "deviants": standardised residual from the X->Y regression
  // line exceeds `z` (default 2.0). x, y are the two concept-score arrays in the
  // same order; returns a Set of indices that fall off the diagonal.
  CLIP.deviantsFromCorrelation = function (x, y, z) {
    z = (z == null) ? 2.0 : z;
    if (!x || !y) return new Set();
    var n = Math.min(x.length, y.length);
    if (n < 2) return new Set();
    var mx = 0, my = 0;
    for (var i = 0; i < n; i++) { mx += x[i]; my += y[i]; }
    mx /= n; my /= n;
    var sxy = 0, sxx = 0;
    for (var i = 0; i < n; i++) { sxy += (x[i] - mx) * (y[i] - my); sxx += (x[i] - mx) * (x[i] - mx); }
    var b = (sxx === 0) ? 0 : sxy / sxx;   // slope
    var a = my - b * mx;                   // intercept
    var resid = new Array(n);
    for (var i = 0; i < n; i++) resid[i] = (y[i] - (a + b * x[i]));
    var mean = 0;
    for (var i = 0; i < n; i++) mean += resid[i];
    mean /= n;
    var sd = 0;
    for (var i = 0; i < n; i++) sd += (resid[i] - mean) * (resid[i] - mean);
    sd = Math.sqrt(sd / n);
    var out = new Set();
    if (sd > 0) {
      for (var i = 0; i < n; i++) {
        if (Math.abs(resid[i] - mean) / sd > z) out.add(i);
      }
    }
    return out;
  };

  // distance between two vectors (euclidean or cosine)
  function distFn(a, b, dist) {
    if (dist === 'cosine') {
      var dot = 0, na = 0, nb = 0;
      for (var i = 0; i < a.length; i++) { dot += a[i] * b[i]; na += a[i] * a[i]; nb += b[i] * b[i]; }
      var d = Math.sqrt(na) * Math.sqrt(nb);
      return d === 0 ? 1 : 1 - dot / d;
    }
    var s = 0;
    for (var i = 0; i < a.length; i++) { var diff = a[i] - b[i]; s += diff * diff; }
    return s;
  }
  function minDist(p, centroids, dist) {
    var best = Infinity;
    for (var i = 0; i < centroids.length; i++) {
      var d = distFn(p, centroids[i], dist);
      if (d < best) best = d;
    }
    return best;
  }

  // k-means. points: number[][], k: int, opts: {distance, maxIter, seed}
  CLIP.kMeans = function (points, k, opts) {
    opts = opts || {};
    var dist = opts.distance || 'euclidean';
    var maxIter = opts.maxIter || 50;
    var rng = CLIP.rng(opts.seed != null ? opts.seed : 1);
    if (!points.length) return { labels: [], centroids: [], k: k, distance: dist };
    if (k <= 0) return { labels: new Array(points.length).fill(0), centroids: [], k: k, distance: dist };
    if (k > points.length) k = points.length;

    // k-means++ init
    var centroids = [points[Math.floor(rng() * points.length)].slice()];
    while (centroids.length < k) {
      var best = null, bestD = -1;
      for (var i = 0; i < points.length; i++) {
        var d = minDist(points[i], centroids, dist);
        if (d > bestD) { bestD = d; best = points[i]; }
      }
      centroids.push(best.slice());
    }

    var labels = new Array(points.length).fill(0);
    for (var it = 0; it < maxIter; it++) {
      var changed = false;
      for (var i = 0; i < points.length; i++) {
        var c = 0, bd = Infinity;
        for (var c2 = 0; c2 < centroids.length; c2++) {
          var d = distFn(points[i], centroids[c2], dist);
          if (d < bd) { bd = d; c = c2; }
        }
        if (labels[i] !== c) { labels[i] = c; changed = true; }
      }
      for (var c2 = 0; c2 < centroids.length; c2++) {
        var sum = new Array(points[0].length).fill(0);
        var cnt = 0;
        for (var i = 0; i < points.length; i++) {
          if (labels[i] === c2) {
            for (var j = 0; j < points[i].length; j++) sum[j] += points[i][j];
            cnt++;
          }
        }
        if (cnt > 0) {
          for (var j = 0; j < sum.length; j++) centroids[c2][j] = sum[j] / cnt;
        }
      }
      if (!changed) break;
    }
    return { labels: labels, centroids: centroids, k: k, distance: dist };
  };

  // PCA: project points (number[][]) onto n dimensions (power iteration + deflation).
  CLIP.pca = function (points, n) {
    var m = points.length, d = points[0].length;
    if (m < 2) return points.map(function (p) { return p.slice(); });
    var mean = new Array(d).fill(0);
    for (var i = 0; i < m; i++) for (var j = 0; j < d; j++) mean[j] += points[i][j];
    for (var j = 0; j < d; j++) mean[j] /= m;
    var X = points.map(function (p) { return p.map(function (v, j) { return v - mean[j]; }); });
    var C = [];
    for (var r = 0; r < d; r++) C.push(new Array(d).fill(0));
    for (var i = 0; i < m; i++) for (var j = 0; j < d; j++) for (var l = 0; l < d; l++) C[j][l] += X[i][j] * X[i][l];
    for (var j = 0; j < d; j++) for (var l = 0; l < d; l++) C[j][l] /= (m - 1);

    var vectors = [];
    var nV = Math.min(n, d);
    for (var e = 0; e < nV; e++) {
      var v = new Array(d).fill(0);
      v[e % d] = 1;
      for (var it = 0; it < 120; it++) {
        var w = new Array(d).fill(0);
        for (var j = 0; j < d; j++) for (var l = 0; l < d; l++) w[j] += C[j][l] * v[l];
        var norm = 0; for (var j = 0; j < d; j++) norm += w[j] * w[j];
        norm = Math.sqrt(norm) || 1;
        v = w.map(function (x) { return x / norm; });
      }
      vectors.push(v);
      for (var j = 0; j < d; j++) for (var l = 0; l < d; l++) C[j][l] -= v[j] * v[l];
    }
    return X.map(function (p) {
      return vectors.map(function (vec) {
        var proj = 0; for (var j = 0; j < d; j++) proj += p[j] * vec[j];
        return proj;
      });
    });
  };

  // Silhouette score (higher is better, in [-1, 1]).
  // points: number[][] (N x d), labels: number[] (length N), maxN: optional subsample size.
  CLIP.silhouette = function (points, labels, maxN) {
    var n = points.length;
    if (n < 3 || !labels || labels.length !== n) return null;
    var order = null;
    if (maxN && n > maxN) {
      order = new Array(n);
      for (var i = 0; i < n; i++) order[i] = i;
      var rng = CLIP.rng(1);
      for (var i = n - 1; i > 0; i--) {
        var j = Math.floor(rng() * (i + 1));
        var t = order[i]; order[i] = order[j]; order[j] = t;
      }
      order = order.slice(0, maxN);
    }
    function dist(a, b) {
      var s = 0;
      for (var j = 0; j < a.length; j++) s += (a[j] - b[j]) * (a[j] - b[j]);
      return Math.sqrt(s);
    }
    var sum = 0, count = 0;
    var m = order ? order.length : n;
    for (var ii = 0; ii < m; ii++) {
      var i = order ? order[ii] : ii;
      var li = labels[i];
      var a = 0, ac = 0, b = 0, bc = 0;
      for (var jj = 0; jj < m; jj++) {
        var j = order ? order[jj] : jj;
        if (j === i) continue;
        var d = dist(points[i], points[j]);
        if (labels[j] === li) { a += d; ac++; }
        else { b += d; bc++; }
      }
      if (ac === 0 || bc === 0) continue;
      a /= ac; b /= bc;
      sum += (b - a) / Math.max(a, b);
      count++;
    }
    if (count === 0) return null;
    return sum / count;
  };

  // Brush (axis-aligned rectangle) selection.
  // points: [{x, y}, ...], rect: {x0, y0, x1, y1}. Returns indices inside.
  CLIP.brushSelect = function (points, rect) {
    var out = [];
    for (var i = 0; i < points.length; i++) {
      var p = points[i];
      if (p.x >= rect.x0 && p.x <= rect.x1 && p.y >= rect.y0 && p.y <= rect.y1) out.push(i);
    }
    return out;
  };

  // CSV serialization. rows: array of objects (or arrays); headers: optional array of column names.
  function csvField(v) {
    if (v === undefined || v === null) return '';
    var s = String(v);
    if (/[",\n]/.test(s)) s = '"' + s.replace(/"/g, '""') + '"';
    return s;
  }
  CLIP.toCSV = function (rows, headers) {
    if (!rows || !rows.length) return '';
    if (!headers) headers = Object.keys(rows[0]);
    var lines = [headers.map(csvField).join(',')];
    rows.forEach(function (row) {
      lines.push(headers.map(function (h) {
        var v = (typeof row === 'object' && row !== null) ? row[h] : row;
        return csvField(v);
      }).join(','));
    });
    return lines.join('\n');
  };

  CLIP.toJSON = function (rows) {
    return JSON.stringify(rows, null, 2);
  };

  // ---- Display helpers (from metadata) ----
  CLIP.displayName = function (path) {
    var md = CLIP.metadata[path];
    if (md && md.catalog) {
      var base = md.catalog.split('/').pop().split('?')[0];
      if (base) return base;
    }
    return path;
  };
  CLIP.displayImage = function (path) {
    var md = CLIP.metadata[path];
    if (md) return md.large || md.catalog || null;
    return null;
  };

  // ---------------------------------------------------------------------------
  // Scene helpers (browser-only)
  // ---------------------------------------------------------------------------
  CLIP.getSpriteByPath = function (path) {
    if (!CLIP.scene) return null;
    for (var i = 0; i < CLIP.scene.children.length; i++) {
      if (CLIP.scene.children[i].userData.path === path) return CLIP.scene.children[i];
    }
    return null;
  };

  CLIP.forEachSprite = function (fn) {
    if (!CLIP.scene) return;
    for (var i = 0; i < CLIP.scene.children.length; i++) fn(CLIP.scene.children[i]);
  };

  // Ordered list of image paths (from imageResults, else embeddings keys).
  CLIP.paths = function () {
    if (CLIP.imageResults) return CLIP.imageResults.map(function (d) { return d.path; });
    if (CLIP.embeddings) return Object.keys(CLIP.embeddings);
    return [];
  };

  // Current 2D extent of the scene (used to normalize new layouts to the same scale).
  CLIP.layoutExtent = function () {
    var xMin = Infinity, xMax = -Infinity, yMin = Infinity, yMax = -Infinity;
    CLIP.forEachSprite(function (s) {
      var x = (s.userData.layout_x !== undefined) ? s.userData.layout_x : s.userData.UMAP_x;
      var y = (s.userData.layout_y !== undefined) ? s.userData.layout_y : s.userData.UMAP_y;
      if (typeof x === 'number') { xMin = Math.min(xMin, x); xMax = Math.max(xMax, x); }
      if (typeof y === 'number') { yMin = Math.min(yMin, y); yMax = Math.max(yMax, y); }
    });
    if (!isFinite(xMin)) return { xMin: -1, xMax: 1, yMin: -1, yMax: 1 };
    return { xMin: xMin, xMax: xMax, yMin: yMin, yMax: yMax };
  };

  // Apply a 2D layout (array aligned with CLIP.paths() order, each [x, y]) to all
  // sprites, normalized to the current extent so the visual scale is preserved.
  CLIP.applyLayout = function (layout, type) {
    var paths = CLIP.paths();
    if (!paths.length || !layout || layout.length !== paths.length) return;
    var idx = {};
    for (var i = 0; i < paths.length; i++) idx[paths[i]] = i;
    var xs = [], ys = [];
    for (var i = 0; i < layout.length; i++) { xs.push(layout[i][0]); ys.push(layout[i][1]); }
    var xMin = Math.min.apply(null, xs), xMax = Math.max.apply(null, xs);
    var yMin = Math.min.apply(null, ys), yMax = Math.max.apply(null, ys);
    var nxr = (xMax - xMin) || 1e-9;
    var nbr = (yMax - yMin) || 1e-9;
    var ext = CLIP.layoutExtent();
    var extXr = (ext.xMax - ext.xMin) || 1;
    var extYr = (ext.yMax - ext.yMin) || 1;
    var cx = (ext.xMax + ext.xMin) / 2;
    var cy = (ext.yMax + ext.yMin) / 2;
    var mx = (xMin + xMax) / 2, my = (yMin + yMax) / 2;
    CLIP.forEachSprite(function (s) {
      var i = idx[s.userData.path];
      if (i == null) return;
      var x = cx + ((layout[i][0] - mx) / nxr) * extXr;
      var y = cy + ((layout[i][1] - my) / nbr) * extYr;
      s.position.set(x, y);
      s.userData.layout_x = x;
      s.userData.layout_y = y;
    });
    CLIP.state.layoutType = type;
  };

  // Re-apply the current visual state to the scene (called after every render).
  CLIP.refresh = function () {
    var state = CLIP.state;
    CLIP.forEachSprite(function (sprite) {
      var path = sprite.userData.path;
      var visible = true;
      if (state.showOnlySelected && !state.selection.has(path)) visible = false;
      if (state.filter) {
        var md = CLIP.metadata[path];
        if (md && md[state.filter.field] !== state.filter.value) visible = false;
      }
      sprite.visible = visible;
    });
    for (var i = 0; i < CLIP.modules.length; i++) CLIP.modules[i].applyState();
  };

  // ---------------------------------------------------------------------------
  // Lifecycle + selection + encoding (shared by feature modules)
  // ---------------------------------------------------------------------------
  CLIP._ready = false;
  CLIP._readyFns = [];

  // Register a callback to run once the scene is populated (immediately if
  // it already is). Modules use this for scene-dependent one-time setup.
  CLIP.onReady = function (fn) {
    if (CLIP._ready) { fn(); }
    else { CLIP._readyFns.push(fn); }
  };

  // Called by the clip-three.js integration once the scene is fully built.
  CLIP.triggerReady = function () {
    if (CLIP._ready) return;
    CLIP._ready = true;
    CLIP.refresh();
    var fns = CLIP._readyFns;
    CLIP._readyFns = [];
    for (var i = 0; i < fns.length; i++) {
      try { fns[i](); } catch (e) { console.error('CLIP module init error:', e); }
    }
  };

  // Set the selected set of image paths and refresh the scene.
  CLIP.setSelected = function (paths) {
    var s = new Set();
    if (Array.isArray(paths)) { for (var i = 0; i < paths.length; i++) s.add(paths[i]); }
    CLIP.state.selection = s;
    if (CLIP.scene) CLIP.refresh();
  };

  // Get the current selected set of image paths (a Set).
  CLIP.getSelected = function () {
    return CLIP.state.selection;
  };

  // Encode text into a CLIP embedding (384-dim). Async. Uses the text-model
  // session loaded by clip-three.js. Returns Promise<Float32Array>.
  CLIP.encodeText = function (text) {
    if (typeof window === 'undefined') {
      return Promise.reject(new Error('encodeText requires a browser'));
    }
    var modelData = window.modelData;
    var session = window.CLIP.onnxTextSession;
    if (!modelData || !modelData[window.MODEL_NAME] || !session) {
      return Promise.reject(new Error('CLIP text session not ready yet'));
    }
    return modelData[window.MODEL_NAME].text.embed(text, session);
  };

  // Palette for cluster colors (deterministic, distinguishable).
  CLIP.clusterColor = function (idx) {
    var colors = [
      [1.00, 0.30, 0.30], [0.30, 0.60, 1.00], [0.30, 1.00, 0.40],
      [1.00, 0.70, 0.20], [0.70, 0.30, 1.00], [0.20, 1.00, 0.90],
      [1.00, 0.50, 0.90], [0.40, 0.90, 0.40],
    ];
    var c = colors[idx % colors.length];
    if (typeof THREE !== 'undefined') return new THREE.Color(c[0], c[1], c[2]);
    return c;
  };

  // Map a screen pixel position to a world point on the z=0 plane (orthographic).
  CLIP.screenToWorld = function (sx, sy, camera) {
    if (typeof THREE === 'undefined' || !camera) return null;
    // NDC: screen (0,0) top-left -> (-1, +1); (width, height) -> (+1, -1).
    var ndc = new THREE.Vector2(
      (sx / window.innerWidth) * 2 - 1,
      -(sy / window.innerHeight) * 2 + 1
    );
    // Intersect the camera ray with the world z=0 plane where the sprites live.
    // This uses the camera's own projection/world matrices, so it is always
    // consistent with what the renderer draws (regardless of zoom/rotation).
    var raycaster = new THREE.Raycaster();
    raycaster.setFromCamera(ndc, camera);
    var plane = new THREE.Plane(new THREE.Vector3(0, 0, 1), 0);
    var point = new THREE.Vector3();
    if (!raycaster.ray.intersectPlane(plane, point)) return null;
    return new THREE.Vector2(point.x, point.y);
  };

  // Wire the feature-panel toggle (always-present DOM).
  if (typeof document !== 'undefined') {
    var _toggleBtn = document.getElementById('feature-panel-toggle');
    if (_toggleBtn) {
      _toggleBtn.addEventListener('click', function () {
        var panel = document.getElementById('feature-panel');
        if (panel) panel.classList.toggle('open');
      });
    }

    // Close button in the panel header (shown while the panel is open).
    var _closeBtn = document.getElementById('feature-panel-close');
    if (_closeBtn) {
      _closeBtn.addEventListener('click', function () {
        var panel = document.getElementById('feature-panel');
        if (panel) panel.classList.remove('open');
      });
    }

    // Step-2 controls card: collapsible on mobile (collapsed by default so the
    // plot stays visible). The desktop sidebar layout is unchanged.
    var _step2 = document.getElementById('step2');
    var _step2Toggle = document.getElementById('step2-collapse-toggle');
    if (_step2 && _step2Toggle) {
      if (window.matchMedia('(max-width: 760px)').matches) {
        _step2.classList.add('collapsed');
      }
      _step2Toggle.addEventListener('click', function () {
        _step2.classList.toggle('collapsed');
      });
    }
  }

})(typeof window !== 'undefined' ? window : this);
