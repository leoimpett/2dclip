# HANDOVER: 2D-CLIP Feature Modules + Visual Design

> **Status: in progress.** Do NOT commit — the next agent is working locally on the
> same checkout. All work is in the working tree, branch `main`, last commit
> `2739b35` ("updated homepage text").

## 1. Goal
Build out the feature modules for the 2D-CLIP image explorer and complete the
**visual design** of the interface. The user explicitly asked for the visual
design ("i did also mean visual design").

The app renders CLIP embeddings of museum image datasets as a scatter of sprites
in a Three.js canvas, with an on-screen feature panel (concepts, selection,
clustering, metadata, close-reading, export).

## 2. Done (in working tree, uncommitted)
- `2dclip.css` — full visual redesign (~883 lines). Modern light theme with a CSS
  design-token system.
- `index.html` — step 1 / step 2 rewrite, new model options, feature panel
  (6 sections), close-reading overlay, feature-module scripts.
- `clip-three.js` — added 3 model variants (`clip_vit_16`,
  `clip_vit_large_14`, `clip_resnet_50`) to `window.modelData`; exposed the
  `window.CLIP` bridge at the end (scene/camera/renderer/embeddings/etc.).
- `features/clip-hub.js` — shared state + pure logic + scene helpers
  (Node + browser compatible).
- `features/concepts.js` — concept search (encode text, score images, highlight
  top-N, ranked list).
- `features/clustering.js` — k-means on the 2D layout, color by cluster,
  silhouette score, legend, clear.
- `features/scatter.js` — two-concept scatter: lay images along two text
  concepts, show Pearson r + off-diagonal deviant highlight (owns the colour
  channel while the deviant toggle is on; loads after clustering.js).
- `features/selection.js` — brush/rectangle selection + click-to-toggle.
  `CLIP.screenToWorld` fixed (NDC + raycast to z=0 plane); verified with exact
  world↔screen round-trip (max error 0 across 295 sprites) and brushSelect
  matching ground truth (160/160).
- `features/metadata.js` — filter by metadata field/value, size sprites by field.
- `features/close-reading.js` — side-by-side magnified viewer overlay.
- `features/export.js` — export selection / scores / clusters as CSV or JSON.
- `test/mock-data.js` — deterministic 5-cluster mock dataset (300 images,
  384-dim).
- `test/run-logic-tests.js` — **30 tests, all passing** (`node test/run-logic-tests.js`).
- `test/cluster-browser-test.html` — browser UI harness (not wired into the main flow).

## 3. Not done
- **All 6 feature modules exist and are implemented** (concepts, selection,
  clustering, metadata, close-reading, export); `node test/run-logic-tests.js`
  → 21 passed, 0 failed.
- **Three.js sprite rendering: verified via JS, visual screenshot still pending.**
  In a real browser the scene loads, sprites are placed (295 for the VandA.json
  corpus), UMAP is computed, and WebGL is active. Positions, brush-select, and
  click-to-toggle were verified with exact world↔screen round-trips (max error 0).
  Headless screenshots came back blank/white — likely a headless/SwiftShader
  WebGL limitation, not a real bug. A real-browser screenshot is still pending
  (screenshot budget is limited) before the visual work is signed off.

## 4. How to run
- Static site (also deployed at https://leoimpett.github.io/2dclip).
- Local: `cd ~/projects/2dclip && python3 -m http.server 8080`, open
  `http://localhost:8080/index.html`.
  - ⚠️ **Requires internet**: CLIP model weights are downloaded from HuggingFace
    at runtime (see §6). First load pulls ~50–100 MB of `.onnx` + tokenizer
    from deno.land.
  - Entry point is `index.html` (NOT the other `index_*.html` files, which are
    upstream variants and were not touched).
- Tests (no server needed): `node test/run-logic-tests.js` → 21 passed, 0 failed.

## 5. The 4 missing modules (spec)
Common pattern for each:
- Put its UI inside its own `<div id="feature-...">` (CSS classes are in
  `2dclip.css`; empty sections are hidden, so only the section shows once
  populated).
- Call `CLIP.registerModule(mod)` with `mod = { applyState() }`. `applyState()`
  is invoked on every `CLIP.refresh()` (after each render and on every state
  change). Use it to set sprite colors/opacity/visibility from `CLIP.state`.
- Use the shared helpers (§6) rather than reimplementing.

- **selection** — brush/rectangle selection on the scatter. Use
  `CLIP.brushSelect(points, rect)` + `CLIP.screenToWorld(sx, sy, camera)` to map
  mouse to world, then `CLIP.setSelected(paths)` and a "show only selected"
  toggle (`state.showOnlySelected`).
- **metadata** — filter by a metadata field/value and size sprites by a field.
  State: `state.filter = {field, value}`, `state.sizeBy = <field>`. Use
  `CLIP.metadata[path]` (has `catalog`, `large`, `title`, `artist`, `year`,
  `tags`).
- **close-reading** — pick a small set of images and view them magnified,
  side by side. Populate `#close-reading-overlay`; state
  `state.closeReading = {paths: [...]}`. Use `CLIP.displayImage(path)` for the
  large image URL and `CLIP.displayName(path)` for labels.
- **export** — export the current selection / scores / clusters as CSV or JSON.
  Use `CLIP.toCSV(rows, headers)` and `CLIP.toJSON(rows)`. Trigger a download
  via a Blob + object URL.

## 6. Feature hub API (`features/clip-hub.js`)
`CLIP` is the single bridge between the Three.js scene and the feature modules.

**State** (`CLIP.state`):
- `concepts: [{label, embedding}]`
- `scores: {path: number[]}` (cosine sim per concept)
- `axis: [0,1]` (which concepts plotted on X/Y)
- `clusters: {labels:{path:int}, k, centroids, distance}`
- `selection: Set<path>`
- `showOnlySelected: bool`
- `colorBy: null | 'cluster'`
- `sizeBy: null | <metadata field>`
- `filter: {field, value} | null`
- `closeReading: {paths:[...]} | null`
- `layoutType: 'umap' | 'pca' | ...`

**Pure logic** (Node-testable, deterministic):
- `CLIP.cosineSimilarity(A, B)`
- `CLIP.computeConceptScores(embeddings, conceptEmbeddings)` → `{path: [s0..sN]}`
- `CLIP.kMeans(points, k, {distance, maxIter, seed})` → `{labels, centroids, k, distance}`
- `CLIP.pca(points, n)` → projected points
- `CLIP.silhouette(points, labels, maxN)` → number in [-1,1] or null
- `CLIP.brushSelect(points, {x0,y0,x1,y1})` → indices
- `CLIP.toCSV(rows, headers)` / `CLIP.toJSON(rows)`
- `CLIP.pearsonCorrelation(x, y)` — Pearson r in [-1,1] (null on bad/constant input)
- `CLIP.deviantsFromCorrelation(x, y, z=2.0)` — `Set` of indices whose standardised regression residual exceeds `z`
- `CLIP.rng(seed)` — deterministic PRNG (mulberry32)

**Scene helpers** (browser-only):
- `CLIP.registerModule(mod)` / `CLIP.modules`
- `CLIP.getSpriteByPath(path)` / `CLIP.forEachSprite(fn)` — sprites carry
  `userData.path`, `userData.UMAP_x/y`, `userData.layout_x/y`
- `CLIP.paths()` — ordered path list
- `CLIP.layoutExtent()` — current 2D extent
- `CLIP.applyLayout(layout, type)` — move sprites to a new layout, normalised to
  the current extent
- `CLIP.refresh()` — apply visibility + call every module's `applyState()`
- `CLIP.onReady(fn)` / `CLIP.triggerReady()` — fire once the scene is populated
- `CLIP.setSelected(paths)` / `CLIP.getSelected()`
- `CLIP.encodeText(text)` → `Promise<Float32Array>` (uses
  `window.CLIP.onnxTextSession`; browser only)
- `CLIP.clusterColor(idx)` → `THREE.Color` (or `[r,g,b]` in Node)
- `CLIP.screenToWorld(sx, sy, camera)` → `THREE.Vector2`
- `CLIP.displayName(path)` / `CLIP.displayImage(path)` — derived from metadata

**Data globals** (set by `clip-three.js`): `CLIP.scene`, `CLIP.renderer`,
`CLIP.camera`, `CLIP.controls`, `CLIP.embeddings` (`{path: number[]}`),
`CLIP.metadata` (`{path: {...}}`), `CLIP.imageResults`, `CLIP.images`,
`CLIP.onnxTextSession`.

## 7. Visual design (design system)
All tokens and components live in `2dclip.css` (~883 lines). Light theme.

**Tokens** (CSS custom properties, top of file):
- `--bg: #f3f4f6` (page), `--surface: #ffffff` (cards), `--accent: #4f46e5`
  (indigo), `--text: #111827`, `--muted: #6b7280`, `--border: #e5e7eb`.
- Radii: 10px (small) / 14px (cards). Soft shadows: `0 1px 2px` and
  `0 8px 24px` for panels.
- Fonts: `system-ui` stack for UI, `ui-monospace` for numbers/paths.

**Layout**:
- Step 1: centered card (max-width ~600px), h1 + a two-column options grid
  (model + dataset).
- Step 2: persistent left sidebar (fixed, ~300px, scrollable card) + the
  Three.js canvas taking the rest.
- Feature panel: right slide-in drawer (340px, `translateX` transition), opened
  by the `☰` FAB (44px circle, top-right) — `#feature-panel` gets class `.open`.
- Progress bars (top-right card), loader spinner, image popup (centered modal,
  blurred backdrop), close-reading overlay.
- Responsive: `@media (max-width: 760px)` collapses grids and panels.

**Components**: buttons (`.btn`, `.btn-primary`), inputs, selects (custom
chevron), checkboxes (`accent-color`), progress bars, tooltip.

## 8. Testing
- `node test/run-logic-tests.js` — 30 tests, **all passing** as of this handover.
  Covers cosine similarity, concept scores, k-means (purity + determinism),
  PCA, silhouette, brush selection, CSV, JSON, Pearson correlation, and
  deviants-from-correlation.
- `test/mock-data.js` — deterministic 5-cluster mock (300 × 384-dim) used by the
  tests and the browser harness.
- `test/cluster-browser-test.html` — browser harness for clustering; not wired
  into the main app flow.

## 9. Gotchas / caveats
- **Do not commit.** Next agent works locally on this same checkout.
- **Headless WebGL**: screenshots in the headless browser came back blank even
  though the scene/UMAP/WebGL were confirmed active. Verify the sprite map
  visually in a **real browser** (Chrome/Chromium with GPU) before signing off
  on the visual work.
- **Remote model loading**: models come from HuggingFace at runtime; the app is
  non-functional offline. The `clip_vit_16` / `clip_vit_large_14` /
  `clip_resnet_50` entries added here point at
  `https://huggingface.co/mlunar/clip-variants/...`.
- All feature modules exist and register via `CLIP.registerModule`; each
  populates its own `#feature-...` div (empty sections stay hidden until
  populated).
- Don't confuse `index.html` (the app being worked on) with the other
  `index_*.html` files (upstream variants, untouched).

## 9a. Local model cache (prior session)
A set of CLIP models was pre-downloaded to `/tmp/clip_models/`.
`clip-image-vit-32-float32.onnx` (335 MB) completed successfully; vit-16 /
vit-14 / resnet-50 visual + textual `.onnx` files are also cached there.
- The app still fetches models from HuggingFace at runtime — this cache is NOT
  referenced by the app. It's useful for offline verification or if you point
  the app at local files.
- `/tmp` is ephemeral; the cache may be cleared on reboot.

## 10. File inventory (relevant)
- `index.html` — entry, step1/step2, feature panel (6 sections).
- `2dclip.css` — full visual design.
- `clip-three.js` — Three.js scene + model loading + `window.CLIP` bridge.
- `features/clip-hub.js` — shared state + logic + scene helpers.
- `features/concepts.js`, `features/clustering.js`, `features/selection.js`,
  `features/metadata.js`, `features/close-reading.js`, `features/export.js`,
  `features/scatter.js` — implemented.
- `test/mock-data.js`, `test/run-logic-tests.js`, `test/cluster-browser-test.html`.
- Datasets: `fitz.json`, `laion.json`, `imagenet.json`, `VandA.json`.
- Model/runtime: `ort.js`, `ort-wasm-simd-threaded.wasm`,
  `bert-text-tokenizer.js`, `bpe_simple_vocab_16e6.mjs`, `umap-js.min.js`,
  `threejs/`, `vips/`.

## 11. Progress log
- **2026-11-30 ~23:10** — Fixed selection bug: `CLIP.screenToWorld` and
  `selection.js` `spriteAt` computed NDC as `sx/width` (0..1) instead of
  `2*(sx/width)-1` (-1..1), so brush-select and click-to-toggle hit the wrong
  area. Replaced with correct NDC + raycaster→z=0-plane intersection. Verified in
  a real browser: exact world↔screen round-trip (max error 0, 295 sprites),
  brushSelect matched ground truth (160/160), click-to-toggle hit correct sprite
  (5/5).

- **2026-12-01** — Added the two-concept scatter feature (the paper's core case study): `features/scatter.js` lays every image along two text concepts via `CLIP.applyLayout`, reports Pearson r + the count of off-diagonal deviants, and (with the toggle) highlights deviants in red. New hub pure-logic helpers `CLIP.pearsonCorrelation` and `CLIP.deviantsFromCorrelation` (Node-tested; now 30 tests passing). Scatter loads after `clustering.js` and owns the colour channel only while the deviant toggle is on, writing a base colour for every sprite so the highlight never survives a toggle-off.
