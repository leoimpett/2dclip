// ============================================================================
// 2D-CLIP "Clustering" feature  (features/clustering.js)
//
// k-means clustering of the images in the *current 2D layout*, so that
// visually coherent groups can be coloured on the scene. Also reports a
// silhouette score (higher = tighter, better-separated clusters) and a legend
// with the size of every cluster.
//
// Clustering runs on the on-screen 2D positions, so the colours always match
// what the user sees. It therefore works in both UMAP mode and concept mode.
//
// Load order: after features/clip-hub.js. Browser only, no server code.
// All the math lives in the hub (CLIP.kMeans / CLIP.silhouette / CLIP.clusterColor);
// this module only wires the UI, the state, and the scene colouring.
// ============================================================================
(function (global) {
  if (typeof global === 'undefined') return;
  var CLIP = global.CLIP;
  if (!CLIP) return;

  var K_DEFAULT = 4;

  // ---------------------------------------------------------------------------
  // UI (built into #feature-clustering once the hub is ready)
  // ---------------------------------------------------------------------------
  function buildUI() {
    var container = document.getElementById('feature-clustering');
    if (!container) return;
    container.innerHTML =
      '<h3>Clustering</h3>' +
      '<div class="row">' +
        '<label>k <input id="cluster-k" class="promptInput" type="number" value="' + K_DEFAULT + '" min="2" max="50" style="width:56px"></label>' +
        '<button id="cluster-compute" class="btn">Cluster</button>' +
        '<button id="cluster-clear" class="btn">Clear</button>' +
      '</div>' +
      '<div class="row">' +
        '<label class="score"><input id="cluster-color" type="checkbox"> colour by cluster</label>' +
      '</div>' +
      '<div id="cluster-results" class="count">Pick k, then press Cluster.</div>' +
      '<div class="smallhelp">Uses the current 2D layout; re-run after switching views.</div>';

    document.getElementById('cluster-compute').addEventListener('click', compute);
    document.getElementById('cluster-clear').addEventListener('click', clear);
    document.getElementById('cluster-color').addEventListener('change', function (e) {
      CLIP.state.colorBy = e.target.checked ? 'cluster' : null;
      CLIP.refresh();
    });
  }

  // On-screen 2D position of every image, in CLIP.paths() order.
  // Uses the sprite's actual rendered position, so it is correct in every view.
  function getLayoutPoints() {
    var paths = CLIP.paths();
    var out = [];
    for (var i = 0; i < paths.length; i++) {
      var s = CLIP.getSpriteByPath(paths[i]);
      if (!s) continue;
      if (typeof s.position.x === 'number' && typeof s.position.y === 'number') {
        out.push({ path: paths[i], x: s.position.x, y: s.position.y });
      }
    }
    return out;
  }

  // ---------------------------------------------------------------------------
  // Compute: k-means on the 2D layout, colour by cluster, report silhouette.
  // ---------------------------------------------------------------------------
  function compute() {
    var kEl = document.getElementById('cluster-k');
    var resultsEl = document.getElementById('cluster-results');
    if (!kEl || !resultsEl) return;
    var k = parseInt(kEl.value, 10);
    if (isNaN(k) || k < 2) k = K_DEFAULT;

    var pts = getLayoutPoints();
    if (pts.length < 3) {
      resultsEl.textContent = 'Not enough images in the scene to cluster (' + pts.length + ' found).';
      return;
    }

    resultsEl.textContent = 'Clustering ' + pts.length + ' images, k=' + k + ' \u2026';
    var points = pts.map(function (p) { return [p.x, p.y]; });
    var res = CLIP.kMeans(points, k, { distance: 'euclidean', seed: 1 });
    var labels = res.labels;

    var labelsByPath = {};
    for (var i = 0; i < pts.length; i++) labelsByPath[pts[i].path] = labels[i];

    var sil = CLIP.silhouette(points, labels, 2000);

    CLIP.state.clusters = { labels: labelsByPath, k: res.k, centroids: res.centroids, distance: res.distance };
    CLIP.state.colorBy = 'cluster';
    var colorCb = document.getElementById('cluster-color');
    if (colorCb) colorCb.checked = true;

    CLIP.refresh();

    // Build the report: silhouette score + per-cluster sizes + legend.
    var counts = new Array(res.k).fill(0);
    for (var l = 0; l < labels.length; l++) counts[labels[l]]++;
    var legend = [];
    for (var c = 0; c < res.k; c++) {
      var col = CLIP.clusterColor(c);
      var cr = (typeof col.r === 'number') ? col.r : col[0];
      var cg = (typeof col.g === 'number') ? col.g : col[1];
      var cb = (typeof col.b === 'number') ? col.b : col[2];
      var css = 'rgb(' + Math.round(cr * 255) + ',' + Math.round(cg * 255) + ',' + Math.round(cb * 255) + ')';
      legend.push(
        '<div class="row"><span style="display:inline-block;width:14px;height:14px;background:' + css +
        ';border:1px solid #000;border-radius:2px"></span> cluster ' + c + ' \u2014 ' + counts[c] + ' images</div>'
      );
    }
    var silText = (sil === null) ? 'n/a' : sil.toFixed(3);
    resultsEl.innerHTML =
      '<div class="count">k=' + res.k + ' \u00b7 silhouette = ' + silText + ' (higher is better)</div>' +
      legend.join('');
  }

  function clear() {
    CLIP.state.clusters = null;
    CLIP.state.colorBy = null;
    var colorCb = document.getElementById('cluster-color');
    if (colorCb) colorCb.checked = false;
    var resultsEl = document.getElementById('cluster-results');
    if (resultsEl) resultsEl.textContent = 'Pick k, then press Cluster.';
    CLIP.refresh();
  }

  // ---------------------------------------------------------------------------
  // Scene state: colour sprites by cluster (white when colouring is off).
  // ---------------------------------------------------------------------------
  CLIP.registerModule({
    applyState: function () {
      var state = CLIP.state;
      if (state.colorBy === 'cluster' && state.clusters) {
        CLIP.forEachSprite(function (s) {
          var label = state.clusters.labels[s.userData.path];
          if (label !== undefined && s.material) {
            s.material.color = CLIP.clusterColor(label);
            s.material.transparent = true;
          }
        });
      } else if (typeof THREE !== 'undefined') {
        CLIP.forEachSprite(function (s) {
          if (s.material) { s.material.color = new THREE.Color(1, 1, 1); s.material.transparent = true; }
        });
      }
    }
  });

  CLIP.onReady(buildUI);
})(typeof window !== 'undefined' ? window : this);
