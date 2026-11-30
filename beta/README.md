# 2D CLIP — beta

A reworked version of the tool, served at `/beta/` while the root keeps the original.

Principles kept from the original:

- **No hosted datasets.** Corpora come live from open collection APIs (Art Institute of Chicago, Cleveland, The Met, Wikimedia Commons, any IIIF manifest) or from precomputed-embedding JSON at any URL. Nothing large lives in this repo.
- **Fully client-side.** CLIP ViT-B/32 runs in the browser via onnxruntime-web (models are fetched from Hugging Face and cached locally). No server, no uploads; local images stay on your machine.

What's new:

- Live collection search and IIIF support; embeddings cached in IndexedDB so repeat loads are instant.
- Axes take prompt ensembles (`a | b`), an optional "versus" term, and templates; scores can be raw, z-scored, or rank percentiles.
- Layouts: concept axes, the sum/difference diagonal (the paper's naked/nude analysis), and UMAP.
- Critical-AI tools: axis entanglement, prompt-template sensitivity, group tables with standard errors, extremes, word probing, nearest neighbours, a "Critique" panel.
- Reproducibility: shareable link, experiment-record JSON (model, framing, prompts, corpus, warnings), CSV, PNG, and embeddings export in the original corpus format.
- Centre-crop vs padded framing, declutter with true positions shown, trend line, keyboard navigation.

Caveats: the live APIs and real ONNX models were not exercised in development (no network); the UI and pipeline were tested with stubbed text embeddings against the legacy corpora. CORS on some museum image hosts may cause skipped images (reported in the status bar and the experiment record).

Tests: `node --test beta/test/`.
