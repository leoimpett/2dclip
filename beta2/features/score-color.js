// ============================================================================
// 2D-CLIP "Color by concept" feature  (features/score-color.js)
//
// Encode a single textual concept, score every image against it, and color the
// 3D scene by score: blue = weak match, red = strong match. Gives an at-a-glance
// view of how well each image matches the concept.
//
// Visual channel: sprite color. This feature only writes colors while its
// toggle is on; when off it leaves other features' colors untouched. It is
// registered AFTER the scatter feature so that, when on, its coloring takes
// precedence (the most recent explicit choice wins).
//
// Load order: after features/clip-hub.js and features/scatter.js.
// Browser only, no server code. Color mapping (CLIP.scoreColor) is Node-tested.
// ============================================================================
(function (global) {
  if (typeof global === 'undefined') return;
  var CLIP = global.CLIP;
  if (!CLIP) return;

  // ---------------------------------------------------------------------------
  // UI (built into #feature-scorecolor on ready)
  // ---------------------------------------------------------------------------
  function buildUI() {
    var container = document.getElementById('feature-scorecolor');
    if (!container) return;
    container.innerHTML =
      '<h3>Color by concept</h3>' +
      '<div class="row"><input id="scorecolor-input" class="promptInput" ' +
        'placeholder="e.g. red, symmetry" style="width:180px"></div>' +
      '<div class="row"><button id="scorecolor-compute" class="btn">Compute</button> ' +
        '<button id="scorecolor-clear" class="btn">Clear</button></div>' +
      '<div class="row"><label class="score"><input type="checkbox" id="scorecolor-on" checked> ' +
        'color scene by score</label></div>' +
      '<div class="row" style="margin-top:6px">' +
        '<div style="height:10px;width:180px;background:linear-gradient(to right, blue, white, red);border:1px solid #444"></div>' +
        '<div class="score" style="margin-top:3px">blue = weak match · red = strong match</div>' +
      '</div>' +
      '<div id="scorecolor-results" class="count">Type a concept and press Compute.</div>';

    document.getElementById('scorecolor-compute').addEventListener('click', compute);
    document.getElementById('scorecolor-input').addEventListener('keydown', function (e) {
      if (e.which === 13) compute();
    });
    document.getElementById('scorecolor-clear').addEventListener('click', function () {
      CLIP.state.scoreColorScores = null;
      CLIP.state.scoreColorLabel = null;
      CLIP.state.scoreColorOn = false;
      var resultsEl = document.getElementById('scorecolor-results');
      if (resultsEl) resultsEl.textContent = 'Type a concept and press Compute.';
    });
    document.getElementById('scorecolor-on').addEventListener('change', function (e) {
      CLIP.state.scoreColorOn = e.target.checked;
      CLIP.refresh();
    });
  }

  // ---------------------------------------------------------------------------
  // Compute: encode the concept, score all images, store, then (if the toggle
  // is on) color the scene.
  // ---------------------------------------------------------------------------
  async function compute() {
    var text = document.getElementById('scorecolor-input').value.trim();
    var resultsEl = document.getElementById('scorecolor-results');
    if (!resultsEl) return;
    if (!text) { resultsEl.textContent = 'Type a concept first.'; return; }
    if (!CLIP.embeddings || !Object.keys(CLIP.embeddings).length) {
      resultsEl.textContent = 'No embeddings loaded yet.';
      return;
    }

    resultsEl.textContent = 'Encoding "' + text + '"…';
    try {
      var emb = await CLIP.encodeText(text);
      var scores = CLIP.computeConceptScores(CLIP.embeddings, [emb]);
      CLIP.state.scoreColorScores = scores;
      CLIP.state.scoreColorLabel = text;
      CLIP.state.scoreColorOn = document.getElementById('scorecolor-on').checked;
      CLIP.refresh();
      resultsEl.textContent = 'Coloring by "' + text + '" (' + Object.keys(scores).length + ' images).';
    } catch (e) {
      resultsEl.textContent = 'Error: ' + (e && e.message ? e.message : e);
      console.error(e);
    }
  }

  // Scene: color sprites by the concept score (blue -> red) while the toggle is
  // on. When off, do nothing so other features' colors are preserved.
  CLIP.registerModule({
    applyState: function () {
      var state = CLIP.state;
      if (!state.scoreColorOn || !state.scoreColorScores) return;
      var scores = state.scoreColorScores;
      var vals = Object.keys(scores).map(function (p) { return scores[p]; });
      if (!vals.length) return;
      var min = Math.min.apply(null, vals);
      var max = Math.max.apply(null, vals);
      CLIP.forEachSprite(function (s) {
        var sc = scores[s.userData.path];
        if (sc === undefined) return;
        var rgb = CLIP.scoreColor(sc, min, max);
        s.material.color.setRGB(rgb[0], rgb[1], rgb[2]);
        s.material.transparent = true;
      });
    }
  });

  CLIP.onReady(buildUI);
})(typeof window !== 'undefined' ? window : this);
