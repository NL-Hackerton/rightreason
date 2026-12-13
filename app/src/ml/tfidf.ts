// TF-IDF vectorizers that reproduce scikit-learn's TfidfVectorizer for the settings used in
// eval/features.py: lowercase, word n-grams (1,2) with token pattern \b\w+\b, char_wb n-grams (3,4),
// sublinear tf, idf weighting and l2 normalisation.

export interface VocabSpec {
  vocab: Record<string, number>;
  idf: number[];
  ngram: [number, number];
}

export type SparseVec = Map<number, number>;

const WORD_RE = /[\p{L}\p{N}_]+/gu;

export function wordNgrams(text: string, [lo, hi]: [number, number]): string[] {
  const tokens = text.toLowerCase().match(WORD_RE) ?? [];
  const out: string[] = [];
  for (let n = lo; n <= hi; n++) {
    for (let i = 0; i + n <= tokens.length; i++) out.push(tokens.slice(i, i + n).join(" "));
  }
  return out;
}

export function charWbNgrams(text: string, [lo, hi]: [number, number]): string[] {
  const doc = text.toLowerCase().replace(/\s\s+/g, " ");
  const out: string[] = [];
  for (const word of doc.split(/\s+/).filter(Boolean)) {
    const w = Array.from(` ${word} `);
    for (let n = lo; n <= hi; n++) {
      let offset = 0;
      out.push(w.slice(offset, offset + n).join(""));
      while (offset + n < w.length) {
        offset += 1;
        out.push(w.slice(offset, offset + n).join(""));
      }
      if (offset === 0) break;
    }
  }
  return out;
}

export function tfidf(grams: string[], spec: VocabSpec): SparseVec {
  const counts = new Map<number, number>();
  for (const g of grams) {
    // Own properties only: tokens such as "constructor" must not resolve to Object.prototype members.
    const j = Object.hasOwn(spec.vocab, g) ? spec.vocab[g] : undefined;
    if (j !== undefined) counts.set(j, (counts.get(j) ?? 0) + 1);
  }
  let norm = 0;
  const vec: SparseVec = new Map();
  for (const [j, c] of counts) {
    const v = (1 + Math.log(c)) * spec.idf[j];
    vec.set(j, v);
    norm += v * v;
  }
  norm = Math.sqrt(norm);
  if (norm > 0) for (const [j, v] of vec) vec.set(j, v / norm);
  return vec;
}
