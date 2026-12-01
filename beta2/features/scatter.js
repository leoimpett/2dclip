// ============================================================================
// 2D-CLIP "Two-concept scatter" feature  (features/scatter.js)
//
// The paper's core case study: lay every image out along two text concepts
// (X, Y) and read off their relationship. Images that follow the diagonal are
// consistent with the two concepts co-occurring; images far from the diagonal
// are "deviants" and can be highlighted.
//
// Visual channel: colour (deviants = warning colour). This module loads after
// features/clustering.js so its colour output wins; when the deviant toggle is
// off it writes nothing, so cluster colours are never clobbered.
// ============================================================================
(function (global) {
  if (typeof global === 'undefined') return;
  var CLIP = global.CLIP;
  if (!CLIP) return;

  var DEVIAANT_COLOR = [1.0, 0.15, 0.15]; // red
  var DEVIANT_Z = 2.0;                    // standardised-residual threshold

  function buildUI() {
    var container = document.getElementById('feature-scatter');
    if (!container) return;
    container.innerHTML =
      '<h3>Two-concept scatter</h3>' +
      '<div class="row"><label>X concept: <input id="scatter-x" class="promptInput" placeholder="e.g. naked" style="width:150px"></label></div>' +
      '<div class="row"><label>Y concept: <input id="scatter-y" class="promptInput" placeholder="e.g. nude" style="width:150px"></label></div>' +
      '<div class="row">' +
      '  <button id="scatter-plot" class="btn">Plot</button> ' +
      '  <button id="scatter-clear" class="btn">Clear</button>' +
      '</div>' +
      '<div class="row"><label class="score"><input id="scatter-deviants" type="checkbox"> highlight deviants</label></div>' +
      '<div id="scatter-results" class="count">Pick two concepts, then press Plot.</div>' +
      '<div class="smallhelp">Images follow the diagonal when the two concepts co-occur; off-diagonal images are highlighted as deviants.</div>';

    document.getElementById('scatter-plot').addEventListener('click', plot);
    document.getElementById('scatter-x').addEventListener('keydown', function (e) { if (e.which === 13) plot(); });
    document.getElementById('scatter-y').addEventListener('keydown', function (e) { if (e.which === 13) plot(); });
    document.getElementById('scatter-clear').addEventListener('click', clear);
    document.getElementById('scatter-deviants').addEventListener('change', function (e) {
      CLIP.state.scatterDeviantHighlight = e.target.checked;
      CLIP.refresh();
    });
  }

  function correlationLabel(r) {
    if (r === null) return 'n/a';
    if (r >= 0.8) return 'strongly correlated';
    if (r >= 0.5) return 'moderately correlated';
    if (r >= 0.2) return 'weakly correlated';
    if (r <= -0.8) return 'strongly negatively correlated';
    if (r <= -0.5) return 'moderately negatively correlated';
    if (r <= -0.2) return 'weakly negatively correlated';
    return 'little / no correlation';
  }

  async function plot() {
    var xEl = document.getElementById('scatter-x');
    var yEl = document.getElementById('scatter-y');
    var resultsEl = document.getElementById('scatter-results');
    if (!xEl || !yEl || !resultsEl) return;
    var x = xEl.value.trim(), y = yEl.value.trim();
    if (!x || !y) { resultsEl.textContent = 'Enter both the X and Y concepts.'; return; }
    if (!CLIP.embeddings || !Object.keys(CLIP.embeddings).length) {
      resultsEl.textContent = 'No image embeddings loaded yet.'; return;
    }
    resultsEl.textContent = 'Encoding "' + x + '" and "' + y + '"…';
    try {
      var ex = await CLIP.encodeText(x);
      var ey = await CLIP.encodeText(y);
      var scores = CLIP.computeConceptScores(CLIP.embeddings, [ex, ey]);
      var paths = CLIP.paths();
      // layout aligned to paths(): [xScore, yScore] per image
      var layout = paths.map(function (p) { return scores[p]; });
      // Scatter along the two concepts (normalized to the current extent).
      CLIP.applyLayout(layout, 'concept');
      // Correlation + deviants.
      var xs = paths.map(function (p) { return scores[p][0]; });
      var ys = paths.map(function (p) { return scores[p][1]; });
      var r = CLIP.pearsonCorrelation(xs, ys);
      var devIdx = CLIP.deviantsFromCorrelation(xs, ys, DEVIANT_Z);
      var deviants = new Set();
      for (var i = 0; i < paths.length; i++) { if (devIdx.has(i)) deviants.add(paths[i]); }
      CLIP.state.scatterConcepts = [x, y];
      CLIP.state.scatterScores = scores;
      CLIP.state.scatterCorrelation = r;
      CLIP.state.scatterDeviants = deviants;
      CLIP.refresh();
      resultsEl.innerHTML =
        '<div class="count">r = ' + (r === null ? 'n/a' : r.toFixed(3)) + ' — ' + correlationLabel(r) + '</div>' +
        '<div class="score">' + deviants.size + ' deviant image(s) off the diagonal</div>';
    } catch (e) {
      resultsEl.textContent = 'Error: ' + (e && e.message ? e.message : e);
      console.error(e);
    }
  }

  function clear() {
    CLIP.state.scatterConcepts = null;
    CLIP.state.scatterScores = null;
    CLIP.state.scatterCorrelation = null;
    CLIP.state.scatterDeviants = null;
    CLIP.state.scatterDeviantHighlight = false;
    var cb = document.getElementById('scatter-deviants');
    if (cb) cb.checked = false;
    var resultsEl = document.getElementById('scatter-results');
    if (resultsEl) resultsEl.textContent = 'Pick two concepts, then press Plot.';
    CLIP.refresh();
  }

  // Base colour for a sprite (cluster colour if clustering is active, else white).
  function baseColor(path) {
    var state = CLIP.state;
    if (state.colorBy === 'cluster' && state.clusters) {
      var label = state.clusters.labels[path];
      if (label !== undefined) return CLIP.clusterColor(label);
    }
    return (typeof THREE !== 'undefined') ? new THREE.Color(1, 1, 1) : [1, 1, 1];
  }

  CLIP.registerModule({
    applyState: function () {
      var state = CLIP.state;
      // Own the colour channel only while the deviant highlight is active, and
      // always write a base colour for every sprite so the highlight never
      // survives a toggle-off.
      if (state.scatterDeviantHighlight && state.scatterDeviants) {
        var deviantColor = (typeof THREE !== 'undefined')
          ? new THREE.Color(DEVIAANT_COLOR[0], DEVIAANT_COLOR[1], DEVIAANT_COLOR[2])
          : DEVIAANT_COLOR;
        CLIP.forEachSprite(function (s) {
          var isDeviant = state.scatterDeviants.has(s.userData.path);
          s.material.color = isDeviant ? deviantColor : baseColor(s.userData.path);
          s.material.transparent = true;
        });
      }
    }
  });

  CLIP.onReady(buildUI);
})(typeof window !== 'undefined' ? window : this);
