// ============================================================================
// 2D-CLIP "Export" feature  (features/export.js)
//
// Exports the current selection, the concept scores, or the cluster labels as
// CSV or JSON. Downloads are triggered client-side via a Blob + object URL
// (no server).
//
// Load order: after features/clip-hub.js. Browser only, no server code.
// Serialization lives in the hub (CLIP.toCSV / CLIP.toJSON).
// ============================================================================
(function (global) {
  if (typeof global === 'undefined') return;
  var CLIP = global.CLIP;
  if (!CLIP) return;

  // ---------------------------------------------------------------------------
  // Row building (pure, derived from CLIP.state + CLIP.metadata)
  // ---------------------------------------------------------------------------

  // Selection rows: path, display name, metadata fields, and any concept scores.
  function selectionRows() {
    var sel = CLIP.getSelected();
    var concepts = CLIP.state.concepts || [];
    var rows = [];
    sel.forEach(function (path) {
      var md = CLIP.metadata[path] || {};
      var row = {
        path: path,
        name: CLIP.displayName(path),
        title: md.title !== undefined ? md.title : '',
        artist: md.artist !== undefined ? md.artist : '',
        year: md.year !== undefined ? md.year : '',
        tags: md.tags !== undefined ? md.tags : ''
      };
      for (var c = 0; c < concepts.length; c++) {
        row['score_' + c + '_' + (concepts[c].label || c)] =
          (CLIP.state.scores && CLIP.state.scores[path] && CLIP.state.scores[path][c]) !== undefined ?
          CLIP.state.scores[path][c] : '';
      }
      rows.push(row);
    });
    return rows;
  }

  // Score rows: one row per image with a column per concept.
  function scoreRows() {
    var concepts = CLIP.state.concepts || [];
    if (!concepts.length || !CLIP.state.scores) return [];
    var rows = [];
    CLIP.paths().forEach(function (path) {
      var row = { path: path, name: CLIP.displayName(path) };
      for (var c = 0; c < concepts.length; c++) {
        row['score_' + c + '_' + (concepts[c].label || c)] = CLIP.state.scores[path][c];
      }
      rows.push(row);
    });
    return rows;
  }

  // Cluster rows: one row per image with its cluster label.
  function clusterRows() {
    var clusters = CLIP.state.clusters;
    if (!clusters || !clusters.labels) return [];
    var rows = [];
    CLIP.paths().forEach(function (path) {
      rows.push({
        path: path,
        name: CLIP.displayName(path),
        cluster: clusters.labels[path] !== undefined ? clusters.labels[path] : ''
      });
    });
    return rows;
  }

  // ---------------------------------------------------------------------------
  // Download helper (Blob + object URL)
  // ---------------------------------------------------------------------------
  function download(filename, text, mimeType) {
    var blob = new Blob([text], { type: mimeType || 'text/plain' });
    var url = URL.createObjectURL(blob);
    var a = document.createElement('a');
    a.href = url;
    a.download = filename;
    document.body.appendChild(a);
    a.click();
    document.body.removeChild(a);
    setTimeout(function () { URL.revokeObjectURL(url); }, 1000);
  }

  // ---------------------------------------------------------------------------
  // UI (built into #feature-export on ready)
  // ---------------------------------------------------------------------------
  function buildUI() {
    var container = document.getElementById('feature-export');
    if (!container) return;

    container.innerHTML =
      '<h3>Export</h3>' +
      '<div class="row">' +
        '<label class="score">what</label>' +
        '<select id="export-what" class="step1selector" style="width:130px">' +
          '<option value="selection">Selection</option>' +
          '<option value="scores">Concept scores</option>' +
          '<option value="clusters">Clusters</option>' +
        '</select>' +
      '</div>' +
      '<div class="row">' +
        '<label class="score">format</label>' +
        '<select id="export-format" class="step1selector" style="width:130px">' +
          '<option value="csv">CSV</option>' +
          '<option value="json">JSON</option>' +
        '</select>' +
      '</div>' +
      '<div class="row">' +
        '<button id="export-btn" class="btn">Download</button>' +
      '</div>' +
      '<div id="export-results" class="count">Choose what to export and press Download.</div>';

    document.getElementById('export-btn').addEventListener('click', doExport);
  }

  function doExport() {
    var what = document.getElementById('export-what').value;
    var format = document.getElementById('export-format').value;
    var resultsEl = document.getElementById('export-results');

    var rows;
    var filename;
    if (what === 'selection') {
      rows = selectionRows();
      filename = '2dclip-selection';
    } else if (what === 'scores') {
      rows = scoreRows();
      filename = '2dclip-scores';
    } else {
      rows = clusterRows();
      filename = '2dclip-clusters';
    }

    if (!rows.length) {
      resultsEl.textContent = 'Nothing to export (' + what + ') — run the corresponding feature first.';
      return;
    }

    var text = format === 'csv' ? CLIP.toCSV(rows) : CLIP.toJSON(rows);
    var ext = format === 'csv' ? 'csv' : 'json';
    download(filename + '.' + ext, text, format === 'csv' ? 'text/csv' : 'application/json');
    resultsEl.textContent = 'Downloaded ' + rows.length + ' rows as ' + ext + '.';
  }

  // ---------------------------------------------------------------------------
  // No scene state needed for export; register a no-op so the hub is complete.
  // ---------------------------------------------------------------------------
  CLIP.registerModule({
    applyState: function () {}
  });

  CLIP.onReady(buildUI);
})(typeof window !== 'undefined' ? window : this);
