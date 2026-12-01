// ============================================================================
// 2D-CLIP "Metadata" feature  (features/metadata.js)
//
// Filter the scatter by a metadata field/value (e.g. artist = X) and size the
// sprites by a metadata field. Fields and values are discovered dynamically
// from CLIP.metadata, so it works for any dataset (the bundled ones only have
// catalog/large/iiif, custom corpora may have title/artist/year/tags, ...).
//
// State: state.filter = {field, value} | null,  state.sizeBy = field | null
//        (the hub's refresh() already applies the filter to visibility).
//
// Load order: after features/clip-hub.js. Browser only, no server code.
// ============================================================================
(function (global) {
  if (typeof global === 'undefined') return;
  var CLIP = global.CLIP;
  if (!CLIP) return;

  var statsCache = {};   // field -> {min, max} of numeric-or-string-length values

  // ---------------------------------------------------------------------------
  // Metadata introspection
  // ---------------------------------------------------------------------------
  function metadataFields() {
    var fields = {};
    for (var p in CLIP.metadata) {
      var md = CLIP.metadata[p];
      if (!md) continue;
      for (var k in md) {
        if (md[k] !== null && md[k] !== undefined) fields[k] = true;
      }
    }
    return Object.keys(fields).sort();
  }

  function fieldValues(field) {
    var vals = {};
    for (var p in CLIP.metadata) {
      var md = CLIP.metadata[p];
      if (!md) continue;
      var v = md[field];
      if (v === null || v === undefined) continue;
      vals[String(v)] = true;
    }
    var out = Object.keys(vals).sort();
    // Cap the list so huge datasets don't create a giant dropdown.
    if (out.length > 100) out = out.slice(0, 100);
    return out;
  }

  // Numeric scale of a field (uses the raw number, or string length).
  function fieldStats(field) {
    if (field in statsCache) return statsCache[field];
    var vals = [];
    for (var p in CLIP.metadata) {
      var md = CLIP.metadata[p];
      if (!md) continue;
      var v = md[field];
      if (v === null || v === undefined) continue;
      vals.push(typeof v === 'number' ? v : String(v).length);
    }
    if (!vals.length) { statsCache[field] = null; return null; }
    var min = Math.min.apply(null, vals);
    var max = Math.max.apply(null, vals);
    statsCache[field] = { min: min, max: max };
    return statsCache[field];
  }

  // 0.5x .. 1.5x sprite scale, normalised to the field's range.
  function sizeMultiplier(stats, v) {
    var x = typeof v === 'number' ? v : String(v).length;
    var range = (stats.max - stats.min) || 1;
    var t = (x - stats.min) / range;
    t = Math.max(0, Math.min(1, t));
    return 0.5 + t * 1.0;
  }

  // ---------------------------------------------------------------------------
  // UI (built into #feature-metadata on ready)
  // ---------------------------------------------------------------------------
  function buildUI() {
    var container = document.getElementById('feature-metadata');
    if (!container) return;

    var fields = metadataFields();
    var fieldOpts = fields.map(function (f) {
      return '<option value="' + f + '">' + f + '</option>';
    }).join('') || '<option value="">(no metadata fields)</option>';

    container.innerHTML =
      '<h3>Metadata</h3>' +
      '<div class="row">' +
        '<label class="score">field</label>' +
        '<select id="meta-field" class="step1selector" style="width:130px">' + fieldOpts + '</select>' +
      '</div>' +
      '<div class="row">' +
        '<label class="score">value</label>' +
        '<select id="meta-value" class="step1selector" style="width:130px"><option value="">(pick field first)</option></select>' +
      '</div>' +
      '<div class="row">' +
        '<button id="meta-apply" class="btn">Apply</button>' +
        '<button id="meta-clear" class="btn">Clear</button>' +
      '</div>' +
      '<div class="row">' +
        '<label class="score">size by</label>' +
        '<select id="meta-sizeby" class="step1selector" style="width:130px">' +
          '<option value="">none</option>' + fieldOpts +
        '</select>' +
      '</div>' +
      '<div id="meta-results" class="count">Filters hide non-matching images.</div>' +
      '<div class="smallhelp">Numeric fields (e.g. year) size by value; text fields by string length.</div>';

    document.getElementById('meta-field').addEventListener('change', function (e) {
      var field = e.target.value;
      var valueSel = document.getElementById('meta-value');
      valueSel.innerHTML = '<option value="">(pick a value)</option>';
      if (field) {
        fieldValues(field).forEach(function (v) {
          valueSel.innerHTML += '<option value="' + v + '">' + v + '</option>';
        });
      }
      CLIP.state.filter = null;   // reset until re-applied
      CLIP.refresh();
    });
    document.getElementById('meta-apply').addEventListener('click', apply);
    document.getElementById('meta-clear').addEventListener('click', clear);
    document.getElementById('meta-sizeby').addEventListener('change', function (e) {
      CLIP.state.sizeBy = e.target.value || null;
      CLIP.refresh();
    });
  }

  function apply() {
    var field = document.getElementById('meta-field').value;
    var value = document.getElementById('meta-value').value;
    if (field && value) {
      CLIP.state.filter = { field: field, value: value };
    } else {
      CLIP.state.filter = null;
    }
    CLIP.refresh();
    var el = document.getElementById('meta-results');
    if (el) el.textContent = field && value ? 'Filter: ' + field + ' = ' + value : 'No filter active.';
  }

  function clear() {
    CLIP.state.filter = null;
    CLIP.state.sizeBy = null;
    var valueSel = document.getElementById('meta-value');
    var sizeBy = document.getElementById('meta-sizeby');
    if (valueSel) valueSel.innerHTML = '<option value="">(pick a value)</option>';
    if (sizeBy) sizeBy.value = '';
    var el = document.getElementById('meta-results');
    if (el) el.textContent = 'No filter active.';
    CLIP.refresh();
  }

  // ---------------------------------------------------------------------------
  // Scene state: scale sprites by the sizeBy field.
  // ---------------------------------------------------------------------------
  CLIP.registerModule({
    applyState: function () {
      var sizeBy = CLIP.state.sizeBy;
      CLIP.forEachSprite(function (s) {
        if (!s.userData.width || !s.userData.height || !s.material) return;
        if (!sizeBy) {
          s.scale.set(s.userData.width, s.userData.height, 1.0);
          return;
        }
        var md = CLIP.metadata[s.userData.path];
        var v = md ? md[sizeBy] : undefined;
        var mult = 1.0;
        if (v !== null && v !== undefined) {
          var stats = fieldStats(sizeBy);
          if (stats) mult = sizeMultiplier(stats, v);
        }
        s.scale.set(s.userData.width * mult, s.userData.height * mult, 1.0);
      });
    }
  });

  CLIP.onReady(buildUI);
})(typeof window !== 'undefined' ? window : this);
