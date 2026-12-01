// ============================================================================
// Deterministic mock dataset for testing the 2D-CLIP features.
//
// Generates a set of 384-dim CLIP-like embeddings that fall into 5 well-
// separated clusters, plus metadata and "concept" embeddings aligned with the
// clusters. Deterministic (seeded), so Node tests and the browser UI harness
// agree.
//
// Usable in both environments:
//   Node:   const mock = require('./mock-data.js');
//   Browser: <script src="mock-data.js"></script>  -> window.__mockCLIPData
// ============================================================================
(function (root) {
  function mulberry32(seed) {
    var s = (seed >>> 0) || 1;
    return function () {
      s |= 0; s = (s + 0x6D2B79F5) | 0;
      var t = Math.imul(s ^ (s >>> 15), 1 | s);
      t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
      return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
    };
  }

  function makeMock() {
    var rng = mulberry32(12345);
    var dim = 384;
    var nClusters = 5;
    var perCluster = 60;

    // One random unit vector per cluster (centres).
    var centers = [];
    for (var c = 0; c < nClusters; c++) {
      var v = new Array(dim);
      for (var j = 0; j < dim; j++) v[j] = rng();
      var norm = 0; for (var j = 0; j < dim; j++) norm += v[j] * v[j];
      norm = Math.sqrt(norm) || 1;
      for (var j = 0; j < dim; j++) v[j] /= norm;
      centers.push(v);
    }

    var artists = ['Artist A', 'Artist B', 'Artist C', 'Artist D', 'Artist E'];
    var embeddings = {};
    var metadata = {};
    var images = [];
    var i = 0;
    for (var c = 0; c < nClusters; c++) {
      for (var p = 0; p < perCluster; p++) {
        var path = 'img_' + String(i).padStart(4, '0') + '.jpg';
        var v = new Array(dim);
        for (var j = 0; j < dim; j++) {
          // cluster centre scaled down, plus small noise
          v[j] = centers[c][j] * 0.9 + (rng() - 0.5) * 0.1;
        }
        embeddings[path] = v;
        metadata[path] = {
          title: 'Title ' + c + '-' + p,
          artist: artists[c],
          year: 1500 + c * 100 + p,
          tags: ['theme_' + c],
        };
        images.push(path);
        i++;
      }
    }

    // Concept embeddings aligned to cluster centres: concept k is high on cluster k.
    var concepts = centers.map(function (v, idx) {
      return { label: 'Concept ' + idx, embedding: v.slice() };
    });

    return {
      dim: dim,
      nClusters: nClusters,
      perCluster: perCluster,
      embeddings: embeddings,
      metadata: metadata,
      concepts: concepts,
      images: images,
    };
  }

  var data = makeMock();
  if (typeof module !== 'undefined' && module.exports) {
    module.exports = data;
  }
  if (root) root.__mockCLIPData = data;
})(typeof window !== 'undefined' ? window : (typeof globalThis !== 'undefined' ? globalThis : this));
