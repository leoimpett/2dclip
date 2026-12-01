// ============================================================================
// 2D-CLIP "Concepts" feature  (features/concepts.js)
//
// Lets the user type a textual concept (e.g. "red", "symmetry"), encodes it
// with the CLIP text model, scores every image against it, highlights the
// best matches, and adds them to the selection.
//
// Visual channel: sprite opacity (matching = bright, others = dimmed).
//
// Load order: after features/clip-hub.js.
// All logic lives in the browser; there is no server-side computation.
// ============================================================================
(function (global) {
  if (typeof global === 'undefined') return;
  var CLIP = global.CLIP;
  if (!CLIP) return;

  var TOP_N_DEFAULT = 20;

  // ---------------------------------------------------------------------------
  // UI (built into #feature-concepts on ready)
  // ---------------------------------------------------------------------------
  function buildUI() {
    var container = document.getElementById('feature-concepts');
    if (!container) return;
    container.innerHTML =
      '<h3>Concepts</h3>' +
      '<div class="row"><input id="concept-input" class="promptInput" placeholder="e.g. red, symmetry" style="width:180px"></div>' +
      '<div class="row"><input id="concept-n" class="promptInput" type="number" value="' + TOP_N_DEFAULT + '" min="1" max="100" style="width:70px"><span class="score">top-N</span></div>' +
      '<div class="row"><button id="concept-compute" class="btn">Compute</button> <button id="concept-clear" class="btn">Clear</button></div>' +
      '<div id="concept-results" class="count">Type a concept and press Compute.</div>';
    document.getElementById('concept-compute').addEventListener('click', compute);
    document.getElementById('concept-input').addEventListener('keydown', function (e) {
      if (e.which === 13) compute();
    });
    document.getElementById('concept-clear').addEventListener('click', function () {
      CLIP.state.concepts = [];
      CLIP.state.scores = null;
      CLIP.state.conceptTopSet = null;
      CLIP.refresh();
    });
  }

  // ---------------------------------------------------------------------------
  // Compute: encode text, score all images, highlight + select top-N.
  // ---------------------------------------------------------------------------
  async function compute() {
    var text = document.getElementById('concept-input').value.trim();
    var n = parseInt(document.getElementById('concept-n').value, 10);
    if (isNaN(n) || n < 1) n = TOP_N_DEFAULT;
    var resultsEl = document.getElementById('concept-results');
    if (!resultsEl) return;
    if (!text) { resultsEl.textContent = 'Type a concept first.'; return; }
    if (!CLIP.embeddings || !Object.keys(CLIP.embeddings).length) {
      resultsEl.textContent = 'No embeddings loaded yet.'; return;
    }

    resultsEl.textContent = 'Encoding "' + text + '"…';
    try {
      var emb = await CLIP.encodeText(text);
      var scores = CLIP.computeConceptScores(CLIP.embeddings, [emb]);
      var paths = CLIP.paths();
      var ranked = paths.map(function (p) {
        return { path: p, score: (scores[p] && scores[p][0]) || 0 };
      }).sort(function (a, b) { return b.score - a.score; });
      var top = ranked.slice(0, n);
      var topSet = new Set(top.map(function (t) { return t.path; }));

      CLIP.state.concepts = [{ label: text, embedding: emb }];
      CLIP.state.scores = scores;
      CLIP.state.conceptTopSet = topSet;

      // Select the top matches.
      CLIP.setSelected(top.map(function (t) { return t.path; }));

      // Show the ranked list.
      var lines = top.map(function (t, i) {
        var name = CLIP.displayName(t.path);
        return '<div class="score">' + (i + 1) + '. ' + name + ' <span>' + t.score.toFixed(3) + '</span></div>';
      }).join('');
      resultsEl.innerHTML = '<div class="count">' + n + ' matches:</div>' + lines;
    } catch (e) {
      resultsEl.textContent = 'Error: ' + (e && e.message ? e.message : e);
      console.error(e);
    }
  }

  // ---------------------------------------------------------------------------
  // Scene state (opacity highlight). Resets to full opacity when no concept.
  // ---------------------------------------------------------------------------
  CLIP.registerModule({
    applyState: function () {
      var state = CLIP.state;
      if (!state.concepts || !state.concepts.length) {
        CLIP.forEachSprite(function (s) {
          s.material.opacity = 1.0;
          s.material.transparent = true;
        });
        return;
      }
      var topSet = state.conceptTopSet;
      if (!topSet) return;
      CLIP.forEachSprite(function (s) {
        s.material.opacity = topSet.has(s.userData.path) ? 1.0 : 0.35;
        s.material.transparent = true;
      });
    }
  });

  CLIP.onReady(buildUI);
})(typeof window !== 'undefined' ? window : this);
