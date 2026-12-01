// ============================================================================
// 2D-CLIP "Concept correlation" feature  (features/correlation.js)
//
// Lets the user type several textual concepts (comma-separated), encodes each
// with the CLIP text model, scores every image against them, and shows a
// Pearson-correlation heatmap between the concepts. Reveals which concepts
// co-vary on the current dataset (e.g. "red" and "warm" usually correlate).
//
// Purely a panel visualization: it does not alter the 3D scene.
//
// Load order: after features/clip-hub.js. Browser only, no server code.
// The pure logic (matrix + summary + color) lives in the hub and is covered by
// Node tests (test/run-logic-tests.js).
// ============================================================================
(function (global) {
  if (typeof global === 'undefined') return;
  var CLIP = global.CLIP;
  if (!CLIP) return;

  // Parse "red, symmetry, landscape" -> ["red", "symmetry", "landscape"].
  function parseConcepts(text) {
    return String(text)
      .split(',')
      .map(function (s) { return s.trim(); })
      .filter(function (s) { return s.length > 0; });
  }

  function esc(s) {
    return String(s)
      .replace(/&/g, '&amp;')
      .replace(/</g, '&lt;')
      .replace(/>/g, '&gt;')
      .replace(/"/g, '&quot;');
  }

  // ---------------------------------------------------------------------------
  // UI (built into #feature-correlation on ready)
  // ---------------------------------------------------------------------------
  function buildUI() {
    var container = document.getElementById('feature-correlation');
    if (!container) return;
    container.innerHTML =
      '<h3>Concept correlation</h3>' +
      '<div class="row"><input id="correlation-input" class="promptInput" ' +
        'placeholder="e.g. red, symmetry, landscape" style="width:250px"></div>' +
      '<div class="row"><button id="correlation-compute" class="btn">Compute</button> ' +
        '<button id="correlation-clear" class="btn">Clear</button></div>' +
      '<div id="correlation-results" class="count">Type 2+ concepts (comma-separated) and press Compute.</div>';

    document.getElementById('correlation-compute').addEventListener('click', compute);
    document.getElementById('correlation-input').addEventListener('keydown', function (e) {
      if (e.which === 13) compute();
    });
    document.getElementById('correlation-clear').addEventListener('click', function () {
      CLIP.state.correlationConcepts = null;
      CLIP.state.correlationScores = null;
      CLIP.state.correlationMatrix = null;
      var resultsEl = document.getElementById('correlation-results');
      if (resultsEl) resultsEl.textContent = 'Type 2+ concepts (comma-separated) and press Compute.';
    });
  }

  // ---------------------------------------------------------------------------
  // Compute: encode every concept, score all images, build the correlation
  // matrix, and render the heatmap + summary.
  // ---------------------------------------------------------------------------
  async function compute() {
    var text = document.getElementById('correlation-input').value.trim();
    var resultsEl = document.getElementById('correlation-results');
    if (!resultsEl) return;
    var concepts = parseConcepts(text);
    if (concepts.length < 2) {
      resultsEl.textContent = 'Enter at least 2 concepts (comma-separated).';
      return;
    }
    if (!CLIP.embeddings || !Object.keys(CLIP.embeddings).length) {
      resultsEl.textContent = 'No embeddings loaded yet.';
      return;
    }

    resultsEl.textContent = 'Encoding ' + concepts.length + ' concepts…';
    try {
      var embeddings = [];
      for (var i = 0; i < concepts.length; i++) {
        embeddings.push(await CLIP.encodeText(concepts[i]));
      }
      var scores = CLIP.computeConceptScores(CLIP.embeddings, embeddings);
      var paths = CLIP.paths();
      var matrix = CLIP.scoresToMatrix(scores, paths);
      if (!matrix) { resultsEl.textContent = 'No scores to correlate.'; return; }
      var corr = CLIP.conceptCorrelationMatrix(matrix);

      CLIP.state.correlationConcepts = concepts;
      CLIP.state.correlationScores = scores;
      CLIP.state.correlationMatrix = corr;

      // Build the heatmap grid (labels on the left, cells to the right).
      var n = concepts.length;
      var cells = '';
      for (var c1 = 0; c1 < n; c1++) {
        cells += '<div class="row">' +
          '<div class="score" style="width:150px;flex-shrink:0">' + esc(concepts[c1]) + '</div>' +
          '<div style="display:flex;gap:2px">';
        for (var c2 = 0; c2 < n; c2++) {
          var r = corr[c1][c2];
          var rgb = (r === null || r === undefined) ? [0.5, 0.5, 0.5] : CLIP.scoreColor(r, -1, 1);
          var color = 'rgb(' + Math.round(rgb[0] * 255) + ',' + Math.round(rgb[1] * 255) + ',' + Math.round(rgb[2] * 255) + ')';
          var lum = 0.299 * rgb[0] + 0.587 * rgb[1] + 0.114 * rgb[2];
          var textColor = lum > 0.6 ? '#111' : '#fff';
          var label = (r === null || r === undefined) ? '–' : r.toFixed(2);
          cells += '<div style="width:36px;height:36px;background:' + color + ';color:' + textColor +
            ';display:flex;align-items:center;justify-content:center;font-size:10px;border:1px solid #333" ' +
            'title="' + esc(concepts[c1]) + ' × ' + esc(concepts[c2]) + ': ' +
            (r === null ? 'n/a' : r.toFixed(3)) + '">' + label + '</div>';
        }
        cells += '</div></div>';
      }

      // Summary: strongest / weakest correlated pair.
      var summary = CLIP.correlationSummary(corr, concepts);
      var lines = [];
      lines.push('<div class="count">' + n + ' concepts × ' + paths.length + ' images, ' + summary.pairs + ' pair' + (summary.pairs === 1 ? '' : 's') + '.</div>');
      if (summary.strongest) {
        lines.push('<div class="score">Most correlated: ' + esc(concepts[summary.strongest.i]) + ' × ' +
          esc(concepts[summary.strongest.j]) + ' <span>' + summary.strongest.r.toFixed(3) + '</span></div>');
      }
      if (summary.weakest) {
        lines.push('<div class="score">Least correlated: ' + esc(concepts[summary.weakest.i]) + ' × ' +
          esc(concepts[summary.weakest.j]) + ' <span>' + summary.weakest.r.toFixed(3) + '</span></div>');
      }
      lines.push('<div class="score" style="margin-top:6px">Heatmap: blue = anti-correlated (−1), white = independent (0), red = correlated (+1)</div>');

      resultsEl.innerHTML = cells + lines.join('');
    } catch (e) {
      resultsEl.textContent = 'Error: ' + (e && e.message ? e.message : e);
      console.error(e);
    }
  }

  // Panel-only feature: no scene state. Register a no-op module for completeness.
  CLIP.registerModule({
    applyState: function () {}
  });

  CLIP.onReady(buildUI);
})(typeof window !== 'undefined' ? window : this);
