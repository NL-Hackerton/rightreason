// Keyword rules (app/src/content/rules.json): instant feedback before the model loads, and the
// first check for "right answer, faulty rule" (number-free phrasings only, see engine.ts).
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

const HAS_DIGIT = /\d/;

/**
 * Apply an item's rules in order; the first matching rule wins.
 * With `numberFree`, patterns that mention specific numbers are ignored, so only general phrasings of a
 * rule count (these transfer to other numbers and were evaluated on real student text, E1_shipped).
 */
export function applyRules(
  rules: KeywordRule[] | undefined,
  text: string,
  answerKey: string,
  { numberFree = false }: { numberFree?: boolean } = {},
): RuleResult {
  const t = text.toLowerCase();
  for (const rule of rules ?? []) {
    if (rule.answer && !rule.answer.includes(answerKey)) continue;
    // A rule whose required patterns mention numbers cannot be checked without them: skip it.
    if (numberFree && (rule.all ?? []).some((p) => HAS_DIGIT.test(p))) continue;
    const any = (rule.any ?? []).filter((p) => !numberFree || !HAS_DIGIT.test(p));
    const all = rule.all ?? [];
    if (!any.length && !all.length) continue;
    if (any.length && !any.some((p) => re(p).test(t))) continue;
    if (all.length && !all.every((p) => re(p).test(t))) continue;
    return { label: rule.label, matched: true };
  }
  return { label: "Neither", matched: false };
}
