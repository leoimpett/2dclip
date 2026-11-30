// Local persistence: embeddings and small thumbnails are cached in IndexedDB
// and model files in the Cache Storage API. Everything stays in the browser.

const DB_NAME = '2dclip-beta';
let dbPromise;

function db() {
  if (!dbPromise) {
    dbPromise = new Promise((resolve, reject) => {
      if (typeof indexedDB === 'undefined') return reject(new Error('IndexedDB unavailable'));
      const req = indexedDB.open(DB_NAME, 1);
      req.onupgradeneeded = () => req.result.createObjectStore('emb');
      req.onsuccess = () => resolve(req.result);
      req.onerror = () => reject(req.error);
    });
  }
  return dbPromise;
}

const wrap = req => new Promise((res, rej) => { req.onsuccess = () => res(req.result); req.onerror = () => rej(req.error); });

export async function getCached(key) {
  try { return await wrap((await db()).transaction('emb').objectStore('emb').get(key)); }
  catch { return undefined; }
}

export async function putCached(key, value) {
  try { await wrap((await db()).transaction('emb', 'readwrite').objectStore('emb').put(value, key)); }
  catch { /* cache is best-effort */ }
}

export async function clearCache() {
  try { await wrap((await db()).transaction('emb', 'readwrite').objectStore('emb').clear()); } catch {}
  try { await caches.delete('2dclip-models'); } catch {}
}

export async function cacheCount() {
  try { return await wrap((await db()).transaction('emb').objectStore('emb').count()); }
  catch { return 0; }
}

export async function fetchModelCached(url, onProgress) {
  let cache = null;
  try { cache = await caches.open('2dclip-models'); } catch {}
  if (cache) {
    const hit = await cache.match(url);
    if (hit) { const buf = await hit.arrayBuffer(); onProgress?.(buf.byteLength, buf.byteLength); return buf; }
  }
  const res = await fetch(url);
  if (!res.ok) throw new Error(`Model download failed (${res.status}): ${url}`);
  const total = +res.headers.get('content-length') || 0;
  const reader = res.body.getReader();
  const chunks = []; let got = 0;
  for (;;) {
    const { done, value } = await reader.read();
    if (done) break;
    chunks.push(value); got += value.length;
    onProgress?.(got, total || got);
  }
  const buf = new Uint8Array(got);
  let o = 0;
  for (const c of chunks) { buf.set(c, o); o += c.length; }
  if (cache) { try { await cache.put(url, new Response(buf.buffer.slice(0))); } catch {} }
  return buf.buffer;
}
