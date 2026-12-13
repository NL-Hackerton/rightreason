// Multinomial logistic-regression head exported by eval/train_app_head.py.
// Features: [word tf-idf | char_wb tf-idf | embedding | template one-hot | is_correct].
import { charWbNgrams, tfidf, wordNgrams, type VocabSpec } from "./tfidf";

export interface ClassifierSpec {
  format: number;
  word: VocabSpec;
  char: VocabSpec;
  embedding: { model: string; dim: number };
  templates: number[];
  classes: string[];
  class_templates: Record<string, number[]>;
  scale: number[];
  intercept: number[];
  n_features: number;
}

export interface Prediction {
  label: string;
  proba: number;
  ranked: { label: string; proba: number }[];
}

export class Classifier {
  readonly spec: ClassifierSpec;
  private readonly weights: Int8Array;
  private readonly charOffset: number;
  private readonly embOffset: number;
  private readonly oneHotOffset: number;
  private readonly correctOffset: number;

  constructor(spec: ClassifierSpec, weights: Int8Array) {
    this.spec = spec;
    this.weights = weights;
    this.charOffset = spec.word.idf.length;
    this.embOffset = this.charOffset + spec.char.idf.length;
    this.oneHotOffset = this.embOffset + spec.embedding.dim;
    this.correctOffset = this.oneHotOffset + spec.templates.length;
    if (this.correctOffset + 1 !== spec.n_features) throw new Error("classifier feature layout mismatch");
    if (weights.length !== spec.classes.length * spec.n_features) throw new Error("classifier weight size mismatch");
  }

  static async load(baseUrl: string): Promise<Classifier> {
    const [specRes, binRes] = await Promise.all([fetch(`${baseUrl}classifier.json`), fetch(`${baseUrl}classifier.bin`)]);
    if (!specRes.ok || !binRes.ok) throw new Error("classifier files not found");
    return new Classifier((await specRes.json()) as ClassifierSpec, new Int8Array(await binRes.arrayBuffer()));
  }

  predict(text: string, embedding: Float32Array | number[], template: number, isCorrect: boolean): Prediction {
    const { spec } = this;
    const word = tfidf(wordNgrams(text, spec.word.ngram), spec.word);
    const char = tfidf(charWbNgrams(text, spec.char.ngram), spec.char);
    const t = spec.templates.indexOf(template);
    const nf = spec.n_features;
    const logits = spec.classes.map((_, k) => {
      const row = k * nf;
      let z = 0;
      for (const [j, v] of word) z += this.weights[row + j] * v;
      for (const [j, v] of char) z += this.weights[row + this.charOffset + j] * v;
      for (let d = 0; d < spec.embedding.dim; d++) z += this.weights[row + this.embOffset + d] * embedding[d];
      if (t >= 0) z += this.weights[row + this.oneHotOffset + t];
      if (isCorrect) z += this.weights[row + this.correctOffset];
      return z * spec.scale[k] + spec.intercept[k];
    });
    const allowed = spec.classes.map(
      (c) => (spec.class_templates[c] ?? []).includes(template) && c.startsWith("True") === isCorrect,
    );
    const max = Math.max(...logits.filter((_, k) => allowed[k]));
    const exp = logits.map((z, k) => (allowed[k] ? Math.exp(z - max) : 0));
    const sum = exp.reduce((a, b) => a + b, 0);
    const ranked = spec.classes
      .map((label, k) => ({ label, proba: sum > 0 ? exp[k] / sum : 0 }))
      .filter((_, k) => allowed[k])
      .sort((a, b) => b.proba - a.proba);
    return { label: ranked[0]?.label ?? (isCorrect ? "True_Neither:NA" : "False_Neither:NA"), proba: ranked[0]?.proba ?? 0, ranked };
  }
}
