// CLIP ViT-B/32 running entirely in the browser through onnxruntime-web.
// Model files are fetched from Hugging Face (not hosted in this repository)
// and cached locally by the browser.
import { ClipTokenizer } from './tokenizer.js';
import { fetchModelCached } from './store.js';
import { normalise } from './stats.js';

const HF = 'https://huggingface.co/rocca/openai-clip-js/resolve/main';
export const MODELS = {
  clip_vit_32_uint8: {
    label: 'CLIP ViT-B/32 (quantised, ~90 MB)',
    image: `${HF}/clip-image-vit-32-uint8.onnx`,
    text: `${HF}/clip-text-vit-32-uint8.onnx`,
  },
  clip_vit_32: {
    label: 'CLIP ViT-B/32 (float32, ~350 MB)',
    image: `${HF}/clip-image-vit-32-float32.onnx`,
    text: `${HF}/clip-text-vit-32-float32-int32.onnx`,
  },
};

const MEAN = [0.48145466, 0.4578275, 0.40821073];
const STD = [0.26862954, 0.26130258, 0.27577711];
const SIZE = 224;

// 'crop' = centre square (what CLIP's own preprocessing does);
// 'pad' = whole image, letterboxed on mid-grey.
export function bitmapToTensorData(bitmap, framing = 'crop') {
  const c = document.createElement('canvas');
  c.width = c.height = SIZE;
  const g = c.getContext('2d', { willReadFrequently: true });
  g.imageSmoothingQuality = 'high';
  const w = bitmap.width, h = bitmap.height;
  if (framing === 'pad') {
    g.fillStyle = 'rgb(122,116,104)';
    g.fillRect(0, 0, SIZE, SIZE);
    const s = SIZE / Math.max(w, h);
    const dw = w * s, dh = h * s;
    g.drawImage(bitmap, (SIZE - dw) / 2, (SIZE - dh) / 2, dw, dh);
  } else {
    const side = Math.min(w, h);
    g.drawImage(bitmap, (w - side) / 2, (h - side) / 2, side, side, 0, 0, SIZE, SIZE);
  }
  const px = g.getImageData(0, 0, SIZE, SIZE).data; // throws if the canvas is tainted
  const out = new Float32Array(3 * SIZE * SIZE), plane = SIZE * SIZE;
  for (let i = 0; i < plane; i++) for (let ch = 0; ch < 3; ch++) out[ch * plane + i] = (px[i * 4 + ch] / 255 - MEAN[ch]) / STD[ch];
  return out;
}

class OrtBackend {
  constructor(modelKey, onStatus) {
    this.modelKey = modelKey;
    this.onStatus = onStatus || (() => {});
    this.sessions = {};
    this.pending = {};
    this.queue = Promise.resolve();
    this.tokenizer = null;
    this.textCache = new Map();
  }

  get name() { return this.modelKey; }

  ensure(kind) {
    if (this.sessions[kind]) return Promise.resolve(this.sessions[kind]);
    if (!this.pending[kind]) {
      this.pending[kind] = (async () => {
        if (typeof ort === 'undefined') throw new Error('onnxruntime-web failed to load (offline?)');
        ort.env.wasm.numThreads = self.crossOriginIsolated ? Math.min(4, navigator.hardwareConcurrency || 2) : 1;
        const buf = await fetchModelCached(MODELS[this.modelKey][kind], (got, total) => this.onStatus(kind, got, total));
        this.sessions[kind] = await ort.InferenceSession.create(buf, { executionProviders: ['wasm'] });
        this.onStatus(kind, 1, 1, true);
        return this.sessions[kind];
      })().catch(e => { delete this.pending[kind]; throw e; });
    }
    return this.pending[kind];
  }

  // Serialise inference so one session is never driven concurrently
  _run(fn) {
    const p = this.queue.then(fn);
    this.queue = p.catch(() => {});
    return p;
  }

  async embedImage(bitmap, framing) {
    const session = await this.ensure('image');
    const data = bitmapToTensorData(bitmap, framing);
    return this._run(async () => {
      const r = await session.run({ input: new ort.Tensor('float32', data, [1, 3, SIZE, SIZE]) });
      return normalise(r.output.data);
    });
  }

  async embedText(text) {
    if (this.textCache.has(text)) return this.textCache.get(text);
    const session = await this.ensure('text');
    this.tokenizer ||= new ClipTokenizer();
    const tokens = Int32Array.from(this.tokenizer.encodeForClip(text));
    const v = await this._run(async () => {
      const r = await session.run({ input: new ort.Tensor('int32', tokens, [1, 77]) });
      return normalise(r.output.data);
    });
    this.textCache.set(text, v);
    return v;
  }
}

const backends = {};

// A test seam: pages can provide window.__CLIP_BACKEND__ to avoid downloading models.
export function getBackend(modelKey, onStatus) {
  if (window.__CLIP_BACKEND__) return window.__CLIP_BACKEND__;
  if (!backends[modelKey]) backends[modelKey] = new OrtBackend(modelKey, onStatus);
  backends[modelKey].onStatus = onStatus || backends[modelKey].onStatus;
  return backends[modelKey];
}
