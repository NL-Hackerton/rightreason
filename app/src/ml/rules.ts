// Keyword fallback used before the model has loaded or if it fails to load.
import type { KeywordRule } from "../content/types";

export interface RuleResult {
  /** "Correct", "Neither" or a misconception key. */
  label: string;
  matched: boolean;
}

const compiled = new Map<string, RegExp>();
function re(p: string): RegExp {
  let r = compiled.get(p);
  if (!r) {
    r = new RegExp(p, "i");
    compiled.set(p, r);
  }
  return r;
}

export function applyRules(rules: KeywordRule[] | undefined, text: string, answerKey: string): RuleResult {
  const t = text.toLowerCase();
  for (const rule of rules ?? []) {
    if (rule.answer && !rule.answer.includes(answerKey)) continue;
    if (rule.any?.length && !rule.any.some((p) => re(p).test(t))) continue;
    if (rule.all?.length && !rule.all.every((p) => re(p).test(t))) continue;
    if (!rule.any?.length && !rule.all?.length) continue;
    return { label: rule.label, matched: true };
  }
  return { label: "Neither", matched: false };
}
