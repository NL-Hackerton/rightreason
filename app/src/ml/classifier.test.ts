import { readFileSync } from "node:fs";
import { resolve } from "node:path";
import { describe, expect, it } from "vitest";
import { Classifier, type ClassifierSpec } from "./classifier";
import { charWbNgrams, wordNgrams } from "./tfidf";

const root = resolve(__dirname, "../..");
const spec = JSON.parse(readFileSync(resolve(root, "public/model/classifier.json"), "utf8")) as ClassifierSpec;
const weights = new Int8Array(readFileSync(resolve(root, "public/model/classifier.bin")));
const golden = JSON.parse(readFileSync(resolve(__dirname, "__fixtures__/golden.json"), "utf8")) as {
  text: string;
  template: number;
  is_correct: number;
  embedding: number[];
  top: string;
  proba: number[];
}[];

describe("tf-idf tokenisation matches scikit-learn", () => {
  it("builds word unigrams and bigrams from \\b\\w+\\b tokens", () => {
    expect(wordNgrams("I added 9+4 = 13!", [1, 2])).toEqual(["i", "added", "9", "4", "13", "i added", "added 9", "9 4", "4 13"]);
  });
  it("builds char_wb n-grams with word padding and counts a short word once", () => {
    expect(charWbNgrams("ab", [3, 4])).toEqual([" ab", "ab ", " ab "]);
  });
});

describe("browser classifier reproduces the Python model", () => {
  const clf = new Classifier(spec, weights);
  for (const g of golden) {
    it(`${g.top} · ${g.text.slice(0, 40)}`, () => {
      const p = clf.predict(g.text, g.embedding, g.template, g.is_correct === 1);
      expect(p.label).toBe(g.top);
      for (const r of p.ranked) {
        expect(r.proba).toBeCloseTo(g.proba[spec.classes.indexOf(r.label)], 4);
      }
    });
  }
});
