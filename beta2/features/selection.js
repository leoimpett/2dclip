// ============================================================================
// 2D-CLIP "Selection" feature  (features/selection.js)
//
// Rectangle (brush) selection on the scatter, plus single-image click-to-toggle.
//
// - Enable "brush mode" to turn off camera panning/zooming and drag a rectangle
//   over the scatter to select every image inside. A click (no drag) toggles
//   the image under the cursor in/out of the selection.
// - "Show only selected" hides everything that is not selected.
//
// Load order: after features/clip-hub.js. Browser only, no server code.
// All math lives in the hub (CLIP.brushSelect / CLIP.screenToWorld);
// this module only wires the UI, the state, and the scene.
// ============================================================================
(function (global) {
  if (typeof global === 'undefined') return;
  var CLIP = global.CLIP;
  if (!CLIP) return;

  var brushActive = false;
  var brushStart = null;   // {x, y} in screen px, or null while not dragging
  var brushRectEl = null;

  // ---------------------------------------------------------------------------
  // UI (built into #feature-selection on ready)
  // ---------------------------------------------------------------------------
  function buildUI() {
    var container = document.getElementById('feature-selection');
    if (!container) return;

    // Brush rectangle overlay (drawn over the canvas while dragging).
    brushRectEl = document.createElement('div');
    brushRectEl.id = 'brush-rect';
    container.innerHTML =
      '<h3>Selection</h3>' +
      '<div class="row">' +
        '<label class="score"><input id="selection-brush" type="checkbox"> brush mode</label>' +
      '</div>' +
      '<div class="row">' +
        '<label class="score"><input id="selection-only" type="checkbox"> show only selected</label>' +
      '</div>' +
      '<div class="row">' +
        '<button id="selection-clear" class="btn">Clear selection</button>' +
      '</div>' +
      '<div id="selection-results" class="count">No selection yet.</div>' +
      '<div class="smallhelp">Brush mode locks the camera. Drag to draw a rectangle, click to toggle a single image.</div>';

    document.getElementById('selection-brush').addEventListener('change', function (e) {
      brushActive = e.target.checked;
      if (CLIP.controls) CLIP.controls.enabled = !brushActive;
    });
    document.getElementById('selection-only').addEventListener('change', function (e) {
      CLIP.state.showOnlySelected = e.target.checked;
      CLIP.refresh();
    });
    document.getElementById('selection-clear').addEventListener('click', function () {
      CLIP.setSelected([]);
    });

    // Window-level pointer handling (canvas fills the whole window).
    window.addEventListener('mousedown', onBrushMouseDown);
    window.addEventListener('mousemove', onBrushMouseMove);
    // Capture phase so we can suppress the image-popup click handler in
    // clip-three.js (bubble phase, same node) while a brush is in flight.
    window.addEventListener('mouseup', onBrushMouseUp, true);
  }

  function isOverUI(event) {
    var t = event.target;
    if (!t || !t.closest) return false;
    return !!(t.closest('#feature-panel') || t.closest('#step2') || t.closest('#close-reading-overlay'));
  }

  function onBrushMouseDown(event) {
    if (!brushActive || isOverUI(event)) return;
    brushStart = { x: event.clientX, y: event.clientY };
    showBrushRect(brushStart.x, brushStart.y, brushStart.x, brushStart.y);
  }

  function onBrushMouseMove(event) {
    if (!brushActive || !brushStart || isOverUI(event)) return;
    showBrushRect(brushStart.x, brushStart.y, event.clientX, event.clientY);
  }

  function onBrushMouseUp(event) {
    if (!brushActive || !brushStart || isOverUI(event)) return;
    var start = brushStart;
    brushStart = null;
    hideBrushRect();
    // Suppress the image-popup click handler (it is a bubble-phase listener
    // on window; stopping here prevents it from running).
    event.stopImmediatePropagation();

    var dx = Math.abs(event.clientX - start.x);
    var dy = Math.abs(event.clientY - start.y);
    if (dx < 3 && dy < 3) {
      // Click: toggle the sprite under the cursor.
      var sprite = spriteAt(event.clientX, event.clientY);
      if (!sprite) return;
      var sel = CLIP.getSelected();
      if (sel.has(sprite.userData.path)) {
        sel.delete(sprite.userData.path);
      } else {
        sel.add(sprite.userData.path);
      }
      CLIP.refresh();
      updateResults();
      return;
    }

    // Brush: map the screen rect to world coordinates and select inside it.
    var w0 = CLIP.screenToWorld(start.x, start.y, CLIP.camera);
    var w1 = CLIP.screenToWorld(event.clientX, event.clientY, CLIP.camera);
    if (!w0 || !w1) return;
    var rect = {
      x0: Math.min(w0.x, w1.x),
      y0: Math.min(w0.y, w1.y),
      x1: Math.max(w0.x, w1.x),
      y1: Math.max(w0.y, w1.y)
    };
    var points = [];
    var paths = [];
    CLIP.forEachSprite(function (s) {
      if (!s.userData.path) return;
      points.push({ x: s.position.x, y: s.position.y });
      paths.push(s.userData.path);
    });
    var idxs = CLIP.brushSelect(points, rect);
    CLIP.setSelected(idxs.map(function (i) { return paths[i]; }));
    updateResults();
  }

  function showBrushRect(x0, y0, x1, y1) {
    if (!brushRectEl) return;
    brushRectEl.style.display = 'block';
    brushRectEl.style.left = Math.min(x0, x1) + 'px';
    brushRectEl.style.top = Math.min(y0, y1) + 'px';
    brushRectEl.style.width = Math.abs(x1 - x0) + 'px';
    brushRectEl.style.height = Math.abs(y1 - y0) + 'px';
  }

  function hideBrushRect() {
    if (brushRectEl) brushRectEl.style.display = 'none';
  }

  function spriteAt(sx, sy) {
    if (!CLIP.scene || typeof THREE === 'undefined') return null;
    // NDC: screen (0,0) top-left -> (-1, +1); (width, height) -> (+1, -1).
    var ndc = new THREE.Vector2(
      (sx / window.innerWidth) * 2 - 1,
      -(sy / window.innerHeight) * 2 + 1
    );
    var raycaster = new THREE.Raycaster();
    raycaster.setFromCamera(ndc, CLIP.camera);
    var intersects = raycaster.intersectObjects(CLIP.scene.children, true);
    for (var i = 0; i < intersects.length; i++) {
      if (intersects[i].object.isSprite) return intersects[i].object;
    }
    return null;
  }

  function updateResults() {
    var el = document.getElementById('selection-results');
    if (!el) return;
    var n = CLIP.getSelected().size;
    el.textContent = n ? n + ' image' + (n > 1 ? 's' : '') + ' selected.' : 'No selection yet.';
  }

  // ---------------------------------------------------------------------------
  // Scene state: highlight selected sprites (keep visibility in the hub).
  // ---------------------------------------------------------------------------
  CLIP.registerModule({
    applyState: function () {
      var state = CLIP.state;
      if (!state.selection || !state.selection.size) {
        CLIP.forEachSprite(function (s) {
          if (s.material) s.material.opacity = 1.0;
        });
        return;
      }
      CLIP.forEachSprite(function (s) {
        if (!s.material) return;
        if (state.selection.has(s.userData.path)) s.material.opacity = 1.0;
        else s.material.opacity = 0.35;
      });
    }
  });

  CLIP.onReady(function () {
    buildUI();
    updateResults();
  });
})(typeof window !== 'undefined' ? window : this);
