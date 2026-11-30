// Corpus adapters. Each one talks directly (CORS) to an existing open
// collection API from the browser — nothing is proxied or re-hosted.
// Normalised item: {id, url, link, title, artist, date, year, classification,
// medium, culture, department, source}

export function parseYear(s) {
  if (s == null) return null;
  if (typeof s === 'number') return s;
  const m = String(s).match(/(-?\d{3,4})/);
  if (!m) return null;
  const y = +m[1];
  return /\b(bc|bce|b\.c\.)/i.test(String(s)) ? -Math.abs(y) : y;
}

const strip = html => String(html ?? '').replace(/<[^>]*>/g, ' ').replace(/&amp;/g, '&').replace(/&quot;/g, '"').replace(/&#0?39;/g, "'").replace(/\s+/g, ' ').trim();

async function getJSON(url, signal) {
  const res = await fetch(url, { signal });
  if (!res.ok) throw new Error(`${new URL(url).host} responded ${res.status}`);
  return res.json();
}

async function pool(items, size, fn, signal) {
  const out = new Array(items.length);
  let next = 0;
  await Promise.all(Array.from({ length: Math.min(size, items.length) }, async () => {
    while (next < items.length) {
      if (signal?.aborted) return;
      const i = next++;
      try { out[i] = await fn(items[i], i); } catch { out[i] = null; }
    }
  }));
  return out;
}

// ---------- Art Institute of Chicago (the collection used in the paper) ----------
async function aic({ query, publicDomain = true }, { limit, onProgress, signal }) {
  const fields = 'id,title,image_id,artist_title,date_display,date_start,classification_title,medium_display,place_of_origin,style_title,department_title';
  const items = [];
  for (let page = 1; items.length < limit && page <= 20; page++) {
    const per = Math.min(100, limit - items.length + 20);
    let url = `https://api.artic.edu/api/v1/artworks/search?q=${encodeURIComponent(query)}&fields=${fields}&limit=${per}&page=${page}`;
    if (publicDomain) url += '&query[term][is_public_domain]=true';
    const j = await getJSON(url, signal);
    const base = j.config?.iiif_url || 'https://www.artic.edu/iiif/2';
    for (const a of j.data) {
      if (!a.image_id || items.length >= limit) continue;
      items.push({
        id: `aic:${a.id}`, url: `${base}/${a.image_id}/full/400,/0/default.jpg`,
        link: `https://www.artic.edu/artworks/${a.id}`, title: a.title, artist: a.artist_title || '',
        date: a.date_display || '', year: a.date_start, classification: a.classification_title || '',
        medium: a.medium_display || '', culture: a.place_of_origin || '', department: a.department_title || '',
        style: a.style_title || '', source: 'Art Institute of Chicago',
      });
    }
    onProgress?.(`Art Institute of Chicago: ${items.length} records`);
    if (!j.data.length || page >= (j.pagination?.total_pages || 1)) break;
  }
  return items;
}

// ---------- Cleveland Museum of Art (CC0) ----------
async function cleveland({ query }, { limit, onProgress, signal }) {
  const items = [];
  for (let skip = 0; items.length < limit && skip < 2000; skip += 100) {
    const url = `https://openaccess-api.clevelandart.org/api/artworks/?q=${encodeURIComponent(query)}&has_image=1&cc0=1&limit=100&skip=${skip}`;
    const j = await getJSON(url, signal);
    for (const a of j.data) {
      const img = a.images?.web?.url;
      if (!img || items.length >= limit) continue;
      items.push({
        id: `cma:${a.id}`, url: img, link: a.url || `https://www.clevelandart.org/art/${a.accession_number}`,
        title: a.title, artist: a.creators?.[0]?.description?.replace(/\s*\(.*$/, '') || '',
        date: a.creation_date || '', year: a.creation_date_earliest, classification: a.type || '',
        medium: a.technique || '', culture: (a.culture || []).join(', '), department: a.department || '',
        source: 'Cleveland Museum of Art',
      });
    }
    onProgress?.(`Cleveland Museum of Art: ${items.length} records`);
    if (j.data.length < 100) break;
  }
  return items;
}

// ---------- The Met (open access) ----------
async function met({ query }, { limit, onProgress, signal }) {
  const s = await getJSON(`https://collectionapi.metmuseum.org/public/collection/v1/search?hasImages=true&q=${encodeURIComponent(query)}`, signal);
  const ids = (s.objectIDs || []).slice(0, Math.ceil(limit * 1.4));
  let done = 0;
  const objs = await pool(ids, 8, async id => {
    const o = await getJSON(`https://collectionapi.metmuseum.org/public/collection/v1/objects/${id}`, signal);
    onProgress?.(`The Met: ${++done}/${ids.length} records`);
    return o;
  }, signal);
  return objs.filter(o => o?.primaryImageSmall).slice(0, limit).map(o => ({
    id: `met:${o.objectID}`, url: o.primaryImageSmall, link: o.objectURL, title: o.title, artist: o.artistDisplayName || '',
    date: o.objectDate || '', year: o.objectBeginDate, classification: o.classification || o.objectName || '',
    medium: o.medium || '', culture: o.culture || o.country || '', department: o.department || '', source: 'The Metropolitan Museum of Art',
  }));
}

// ---------- Wikimedia Commons (category or text search) ----------
async function commons({ query }, { limit, onProgress, signal }) {
  const q = query.trim();
  const isCat = /^category:/i.test(q);
  const base = 'https://commons.wikimedia.org/w/api.php?action=query&format=json&origin=*&prop=imageinfo&iiprop=url|mime|extmetadata&iiurlwidth=400';
  const gen = isCat
    ? `&generator=categorymembers&gcmtitle=${encodeURIComponent(q.replace(/^category:/i, 'Category:'))}&gcmtype=file&gcmlimit=50`
    : `&generator=search&gsrnamespace=6&gsrsearch=${encodeURIComponent('filetype:bitmap ' + q)}&gsrlimit=50`;
  const items = [];
  let cont = '';
  while (items.length < limit) {
    const j = await getJSON(base + gen + cont, signal);
    for (const p of Object.values(j.query?.pages || {}).sort((a, b) => (a.index ?? 0) - (b.index ?? 0))) {
      const ii = p.imageinfo?.[0];
      if (!ii || !/^image\/(jpeg|png|webp)/.test(ii.mime) || items.length >= limit) continue;
      const m = ii.extmetadata || {};
      const v = k => strip(m[k]?.value);
      const date = v('DateTimeOriginal') || v('DateTime');
      items.push({
        id: `commons:${p.pageid}`, url: ii.thumburl || ii.url, link: ii.descriptionurl,
        title: v('ObjectName') || p.title.replace(/^File:/, ''), artist: v('Artist'), date, year: parseYear(date),
        classification: '', medium: '', culture: '', department: '', source: 'Wikimedia Commons',
        licence: v('LicenseShortName'),
      });
    }
    onProgress?.(`Wikimedia Commons: ${items.length} files`);
    if (!j.continue) break;
    cont = '&' + Object.entries(j.continue).map(([k, val]) => `${k}=${encodeURIComponent(val)}`).join('&');
  }
  return items;
}

// ---------- Any IIIF Presentation manifest or collection (v2 or v3) ----------
const asArray = x => x == null ? [] : Array.isArray(x) ? x : [x];

export function iiifLabel(l) {
  if (l == null) return '';
  if (typeof l === 'string') return l;
  if (Array.isArray(l)) return iiifLabel(l[0]);
  if (l['@value']) return l['@value'];
  const first = Object.values(l)[0];
  return first ? iiifLabel(first) : '';
}

function iiifServiceImage(svc, size = 400) {
  const s = asArray(svc)[0];
  const id = s && (s['@id'] || s.id);
  return id ? `${id.replace(/\/$/, '')}/full/${size},/0/default.jpg` : null;
}

function iiifMetaFields(manifest) {
  const out = {};
  for (const m of asArray(manifest.metadata)) {
    const k = iiifLabel(m.label).toLowerCase(), v = strip(iiifLabel(m.value));
    if (/creator|artist|author|maker/.test(k)) out.artist ||= v;
    else if (/date|created/.test(k)) out.date ||= v;
    else if (/medium|material|technique/.test(k)) out.medium ||= v;
    else if (/type|classification|object name/.test(k)) out.classification ||= v;
    else if (/culture|place|origin|country/.test(k)) out.culture ||= v;
  }
  return out;
}

export function iiifThumb(x, size = 400) {
  const t = asArray(x.thumbnail)[0];
  if (t) {
    const viaService = iiifServiceImage(t.service, size);
    if (viaService) return viaService;
    return typeof t === 'string' ? t : (t['@id'] || t.id);
  }
  return null;
}

// First canvas image of a manifest (v2 and v3)
export function iiifFirstImage(manifest, size = 400) {
  const c2 = manifest.sequences?.[0]?.canvases?.[0];
  if (c2) {
    const res = c2.images?.[0]?.resource;
    return iiifServiceImage(res?.service, size) || iiifThumb(c2, size) || res?.['@id'];
  }
  const c3 = manifest.items?.[0];
  if (c3) {
    const body = asArray(c3.items?.[0]?.items?.[0]?.body)[0];
    return iiifServiceImage(body?.service, size) || iiifThumb(c3, size) || body?.id;
  }
  return iiifThumb(manifest, size);
}

export function iiifCanvasItems(manifest, size = 400) {
  const canvases = manifest.sequences?.[0]?.canvases || manifest.items || [];
  return canvases.map((c, i) => {
    const img = manifest.sequences ? (iiifServiceImage(c.images?.[0]?.resource?.service, size) || iiifThumb(c, size) || c.images?.[0]?.resource?.['@id'])
      : (iiifServiceImage(asArray(c.items?.[0]?.items?.[0]?.body)[0]?.service, size) || iiifThumb(c, size) || asArray(c.items?.[0]?.items?.[0]?.body)[0]?.id);
    return { id: c['@id'] || c.id || `canvas-${i}`, label: iiifLabel(c.label), url: img };
  }).filter(c => c.url);
}

async function iiif({ url }, { limit, onProgress, signal }) {
  const root = await getJSON(url, signal);
  const type = root['@type'] || root.type || '';
  const rootId = root['@id'] || root.id || url;
  const meta = iiifMetaFields(root);
  const attribution = strip(iiifLabel(root.attribution) || iiifLabel(root.requiredStatement?.value)) || new URL(url).host;

  if (/Collection/.test(type)) {
    const refs = [...asArray(root.manifests), ...asArray(root.members).filter(m => /Manifest/.test(m['@type'] || m.type)), ...asArray(root.items).filter(m => /Manifest/.test(m.type))].slice(0, limit);
    let done = 0;
    const res = await pool(refs, 6, async ref => {
      const id = ref['@id'] || ref.id;
      let img = iiifThumb(ref);
      let extra = {};
      if (!img) { const m = await getJSON(id, signal); img = iiifFirstImage(m); extra = iiifMetaFields(m); }
      onProgress?.(`IIIF: ${++done}/${refs.length} manifests`);
      return { id: `iiif:${id}`, url: img, link: id, title: iiifLabel(ref.label), artist: extra.artist || '', date: extra.date || '', year: parseYear(extra.date),
        classification: extra.classification || '', medium: extra.medium || '', culture: extra.culture || '', department: '', source: attribution };
    }, signal);
    return res.filter(r => r?.url);
  }

  // A single manifest: each canvas (page / image) becomes an item
  return iiifCanvasItems(root).slice(0, limit).map(c => ({
    id: `iiif:${rootId}#${c.id}`, url: c.url, link: rootId, title: c.label || iiifLabel(root.label), artist: meta.artist || '', date: meta.date || '',
    year: parseYear(meta.date), classification: meta.classification || '', medium: meta.medium || '', culture: meta.culture || '', department: '', source: attribution,
  }));
}

// ---------- Precomputed corpora ({url: {embeddings, metadata}}) ----------
// These need no image downloads for embedding: vectors come with the file.
async function precomputed({ url, label }, { onProgress, signal }) {
  onProgress?.('Downloading precomputed embeddings…');
  const j = await getJSON(url, signal);
  const host = label || new URL(url, location.href).pathname.split('/').pop();
  return Object.entries(j).map(([key, v]) => {
    const md = v.metadata || {};
    const file = decodeURIComponent(key.split('/').pop().split('?')[0]);
    return {
      id: `pre:${key}`, url: key, link: md.catalog || key, title: md.title || file, artist: md.artist || '',
      date: md.date || '', year: parseYear(md.year ?? md.date), classification: md.classification || '', medium: md.medium || '',
      culture: md.culture || '', department: '', source: host, vec: v.embeddings,
    };
  });
}

export const ADAPTERS = {
  aic: { label: 'Art Institute of Chicago', run: aic, example: 'nude', help: 'Searches the AIC public API. Public-domain works only (by default).' },
  cleveland: { label: 'Cleveland Museum of Art', run: cleveland, example: 'landscape', help: 'CC0 works from the CMA Open Access API.' },
  met: { label: 'The Met (Open Access)', run: met, example: 'silk', help: 'One request per object, so a little slower.' },
  commons: { label: 'Wikimedia Commons', run: commons, example: 'Category:Paintings by Francisco Goya', help: 'A category ("Category:…") or free-text search.' },
  iiif: { label: 'IIIF manifest / collection URL', run: iiif, example: 'https://…/manifest.json', help: 'Any institution publishing IIIF Presentation v2 or v3.' },
  precomputed: { label: 'Precomputed embeddings (URL)', run: precomputed, example: 'https://…/corpus.json', help: 'JSON of {imageUrl: {embeddings, metadata}}, as exported by this tool.' },
};

// Legacy corpora already hosted alongside the original tool. They are referenced
// by relative URL and not copied.
export const LEGACY_CORPORA = [
  { url: '../fitz.json', label: 'Fitzwilliam Museum (legacy 2DCLIP)' },
  { url: '../VandA.json', label: 'V&A wallpapers (legacy 2DCLIP)' },
  { url: '../imagenet.json', label: 'ImageNet sample (training-set corpus)' },
  { url: '../laion.json', label: 'LAION sample (training-set corpus)' },
];

export async function loadFromAdapter(kind, params, opts) {
  const a = ADAPTERS[kind];
  if (!a) throw new Error('Unknown source ' + kind);
  return a.run(params, opts);
}

// Local files (from <input webkitdirectory> or drag and drop)
export function itemsFromFiles(files) {
  return [...files].filter(f => /^image\//.test(f.type) || /\.(jpe?g|png|webp|gif|avif)$/i.test(f.name)).map(f => {
    const path = f.webkitRelativePath || f.name;
    return {
      id: `local:${path}:${f.size}:${f.lastModified}`, blob: f, link: '', title: f.name,
      artist: '', date: '', year: null, classification: '', medium: '', culture: '',
      department: path.includes('/') ? path.split('/').slice(0, -1).join('/') : '', source: 'local files',
    };
  });
}
