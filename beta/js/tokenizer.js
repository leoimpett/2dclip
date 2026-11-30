// CLIP BPE tokenizer. The 49k-merge vocabulary file already lives in the repo
// root (shared with the original tool), so it is not duplicated here.
import vocabData from '../../bpe_simple_vocab_16e6.mjs';

// Same ordering as OpenAI's bytes_to_unicode() (python dict insertion order)
function bytesToUnicode() {
  const bs = [];
  const range = (a, b) => { for (let i = a; i <= b; i++) bs.push(i); };
  range(33, 126); range(161, 172); range(174, 255);
  const cs = bs.slice();
  let n = 0;
  for (let b = 0; b < 256; b++) if (!bs.includes(b)) { bs.push(b); cs.push(256 + n++); }
  return bs.map((b, i) => [b, String.fromCharCode(cs[i])]);
}

const SOT = 49406, EOT = 49407, CONTEXT = 77;

export class ClipTokenizer {
  constructor() {
    const pairs = bytesToUnicode();
    this.byteEncoder = Object.fromEntries(pairs);
    const merges = vocabData.text.split('\n').slice(1, 49152 - 256 - 2 + 1).map(m => m.split(' '));
    let vocab = pairs.map(p => p[1]);
    vocab = [...vocab, ...vocab.map(v => v + '</w>'), ...merges.map(m => m.join('')), '<|startoftext|>', '<|endoftext|>'];
    this.encoder = new Map(vocab.map((v, i) => [v, i]));
    this.ranks = new Map(merges.map((m, i) => [m[0] + ' ' + m[1], i]));
    this.cache = new Map();
    this.pat = /<\|startoftext\|>|<\|endoftext\|>|'s|'t|'re|'ve|'m|'ll|'d|[\p{L}]+|[\p{N}]|[^\s\p{L}\p{N}]+/giu;
  }

  bpe(token) {
    if (this.cache.has(token)) return this.cache.get(token);
    let word = [...token.slice(0, -1), token.slice(-1) + '</w>'];
    const pairsOf = w => w.slice(1).map((c, i) => [w[i], c]);
    let pairs = pairsOf(word);
    if (!pairs.length) return [token + '</w>'];
    for (;;) {
      let best = null, bestRank = Infinity;
      for (const p of pairs) {
        const r = this.ranks.get(p[0] + ' ' + p[1]);
        if (r !== undefined && r < bestRank) { bestRank = r; best = p; }
      }
      if (!best) break;
      const next = [];
      for (let i = 0; i < word.length;) {
        if (i < word.length - 1 && word[i] === best[0] && word[i + 1] === best[1]) { next.push(best[0] + best[1]); i += 2; }
        else next.push(word[i++]);
      }
      word = next;
      if (word.length === 1) break;
      pairs = pairsOf(word);
    }
    this.cache.set(token, word);
    return word;
  }

  encode(text) {
    text = text.replace(/\s+/g, ' ').trim().toLowerCase();
    const out = [];
    for (const m of text.matchAll(this.pat)) {
      const tok = [...m[0]].map(ch => this.byteEncoder[ch.charCodeAt(0)] ?? '').join('');
      for (const b of this.bpe(tok)) out.push(this.encoder.get(b));
    }
    return out;
  }

  // Start/end tokens and zero padding to the 77-token context
  encodeForClip(text) {
    const t = [SOT, ...this.encode(text).slice(0, CONTEXT - 2), EOT];
    while (t.length < CONTEXT) t.push(0);
    return t;
  }
}
