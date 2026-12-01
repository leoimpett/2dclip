// ============================================================================
// 2D-CLIP "Close reading" feature  (features/close-reading.js)
//
// Picks a small set of images (from the current selection) and shows them
// magnified, side by side, in a full-screen overlay (#close-reading-overlay).
//
// State: state.closeReading = {paths: [...]} | null
//
// Load order: after features/clip-hub.js. Browser only, no server code.
// Image URLs / labels come from the hub (CLIP.displayImage / CLIP.displayName).
// ============================================================================
(function (global) {
  if (typeof global === 'undefined') return;
  var CLIP = global.CLIP;
  if (!CLIP) return;

  var MAX_IMAGES = 6;
  var renderedPaths = null;

  // ---------------------------------------------------------------------------
  // UI (built into #feature-close-reading on ready)
  // ---------------------------------------------------------------------------
  function buildUI() {
    var container = document.getElementById('feature-close-reading');
    if (!container) return;

    container.innerHTML =
      '<h3>Close reading</h3>' +
      '<div class="row">' +
        '<button id="cr-add" class="btn">Add selected images</button>' +
        '<button id="cr-clear" class="btn">Clear</button>' +
      '</div>' +
      '<div id="cr-results" class="count">Select images first (e.g. with the brush), then add them to view side by side.</div>' +
      '<div class="smallhelp">Up to ' + MAX_IMAGES + ' images per session. Click a corner of a card to remove it.</div>';

    document.getElementById('cr-add').addEventListener('click', addSelected);
    document.getElementById('cr-clear').addEventListener('click', clear);
  }

  function addSelected() {
    var sel = CLIP.getSelected();
    if (!sel || !sel.size) {
      setStatus('Nothing selected — brush or click images first.');
      return;
    }
    var current = (CLIP.state.closeReading && CLIP.state.closeReading.paths) || [];
    var add = [];
    sel.forEach(function (p) {
      if (current.indexOf(p) === -1 && add.length < MAX_IMAGES - current.length) add.push(p);
    });
    if (!add.length) {
      setStatus('Nothing new to add (max ' + MAX_IMAGES + ' images).');
      return;
    }
    CLIP.state.closeReading = { paths: current.concat(add) };
    renderOverlay();
    updateResults();
  }

  function clear() {
    CLIP.state.closeReading = null;
    renderOverlay();
    updateResults();
  }

  function removePath(path) {
    if (!CLIP.state.closeReading) return;
    var paths = CLIP.state.closeReading.paths.filter(function (p) { return p !== path; });
    if (!paths.length) CLIP.state.closeReading = null;
    else CLIP.state.closeReading = { paths: paths };
    renderOverlay();
    updateResults();
  }

  // ---------------------------------------------------------------------------
  // Overlay rendering
  // ---------------------------------------------------------------------------
  function renderOverlay() {
    var overlay = document.getElementById('close-reading-overlay');
    if (!overlay) return;
    var paths = (CLIP.state.closeReading && CLIP.state.closeReading.paths) || [];
    if (!paths.length) {
      overlay.classList.remove('open');
      overlay.innerHTML = '';
      renderedPaths = null;
      return;
    }

    var html =
      '<button id="close-reading-close" title="Close">&times;</button>' +
      '<div id="close-reading-content"></div>';
    overlay.innerHTML = html;

    var content = document.getElementById('close-reading-content');
    var slots = paths.map(function (path) {
      var img = CLIP.displayImage(path) || '';
      var name = CLIP.displayName(path);
      return '<div class="cr-slot">' +
        '<button class="cr-close" data-path="' + esc(path) + '" title="Remove">&times;</button>' +
        '<img class="cr-img" src="' + esc(img) + '" alt="' + esc(name) + '">' +
        '<div class="cr-meta">' + esc(name) + '</div>' +
        '</div>';
    }).join('');
    content.innerHTML = slots;

    content.querySelectorAll('.cr-close').forEach(function (btn) {
      btn.addEventListener('click', function () {
        removePath(btn.getAttribute('data-path'));
      });
    });

    document.getElementById('close-reading-close').addEventListener('click', clear);
    overlay.classList.add('open');
    renderedPaths = paths;
  }

  // ---------------------------------------------------------------------------
  // Scene state: keep the overlay in sync with state.closeReading.
  // ---------------------------------------------------------------------------
  CLIP.registerModule({
    applyState: function () {
      var paths = (CLIP.state.closeReading && CLIP.state.closeReading.paths) || [];
      var overlay = document.getElementById('close-reading-overlay');
      if (!overlay) return;
      if (!paths.length) {
        overlay.classList.remove('open');
        renderedPaths = null;
        return;
      }
      if (renderedPaths && renderedPaths.join('|') === paths.join('|')) return;
      renderOverlay();
    }
  });

  function updateResults() {
    var el = document.getElementById('cr-results');
    if (!el) return;
    var n = (CLIP.state.closeReading && CLIP.state.closeReading.paths.length) || 0;
    if (n) el.textContent = n + ' image' + (n > 1 ? 's' : '') + ' in close reading.';
  }

  function setStatus(text) {
    var el = document.getElementById('cr-results');
    if (el) el.textContent = text;
  }

  // Escape attribute/HTML text so metadata values can't break the markup.
  function esc(s) {
    return String(s).replace(/&/g, '&amp;').replace(/</g, '&lt;').replace(/>/g, '&gt;').replace(/"/g, '&quot;');
  }

  CLIP.onReady(buildUI);
})(typeof window !== 'undefined' ? window : this);
