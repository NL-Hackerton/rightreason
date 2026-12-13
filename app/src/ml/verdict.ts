// Turns (answer correctness, reasoning label, model certainty, self-reported confidence) into a verdict.

export type ReasonKind = "correct" | "misconception" | "neither";

export type VerdictKind =
  | "secure" // right answer, sound reason, confident
  | "fragile" // right answer, sound reason, unsure
  | "lucky" // right answer, faulty rule
  | "unexplained" // right answer, no visible reasoning
  | "confident-misconception" // wrong answer, faulty rule, confident
  | "misconception" // wrong answer, faulty rule, unsure
  | "unclear-wrong" // wrong answer, no visible reasoning
  | "slip"; // wrong answer but sound reasoning

export interface Diagnosis {
  isCorrect: boolean;
  reason: ReasonKind;
  misconception: string | null;
  /** Probability of the top label (1 for keyword rules that matched). */
  certainty: number;
  source: "model" | "rules" | "answer";
  /** Model certainty below the abstain threshold: ask for a clearer explanation first. */
  abstain: boolean;
  /** Model suspects a faulty rule behind a correct answer but is not sure enough to say so (offered as an optional check). */
  suspected: string | null;
}

/** Confidence scale shown to students: 1 guessed, 2 unsure, 3 fairly sure, 4 certain. */
export function verdictOf(d: Diagnosis, confidence: number): VerdictKind {
  const sure = confidence >= 3;
  if (d.isCorrect) {
    if (d.reason === "misconception") return "lucky";
    if (d.reason === "neither") return "unexplained";
    return sure ? "secure" : "fragile";
  }
  if (d.reason === "misconception") return sure ? "confident-misconception" : "misconception";
  if (d.reason === "correct") return "slip";
  return "unclear-wrong";
}

/** Parse a classifier label such as "True_Misconception:Tacking". */
export function parseLabel(label: string): { isCorrect: boolean; reason: ReasonKind; misconception: string | null } {
  const [cat, mis] = label.split(":");
  const isCorrect = cat.startsWith("True");
  if (cat.endsWith("Misconception")) return { isCorrect, reason: "misconception", misconception: mis ?? null };
  if (cat.endsWith("Correct")) return { isCorrect, reason: "correct", misconception: null };
  return { isCorrect, reason: "neither", misconception: null };
}

/** Counts towards the "understanding rate": right answer with sound reasoning. */
export function understood(v: VerdictKind): boolean {
  return v === "secure" || v === "fragile";
}

export const VERDICT_TEXT: Record<VerdictKind, { title: string; body: string; tone: "good" | "warn" | "info" }> = {
  secure: { title: "Right answer, right reason", body: "Your reasoning holds up and you were confident. Try a harder one.", tone: "good" },
  fragile: { title: "Right reason, but you weren't sure", body: "Your reasoning is sound. One more question to build confidence.", tone: "good" },
  lucky: { title: "Right answer, shaky reason", body: "Your answer is correct, but the rule you used won't always work. Let's test it.", tone: "warn" },
  unexplained: { title: "Right answer, but how?", body: "Your answer is correct. Tell us a bit more about how you got it.", tone: "info" },
  "confident-misconception": { title: "A confident rule that breaks", body: "You felt sure, which makes this a great moment to test the rule you used.", tone: "warn" },
  misconception: { title: "Let's test that rule", body: "The rule you used gives the wrong answer here. Try this question.", tone: "warn" },
  "unclear-wrong": { title: "Not quite. Walk us through it", body: "Your answer isn't right. Explaining one step will help find where it went wrong.", tone: "info" },
  slip: { title: "Good reasoning, small slip", body: "Your method sounds right but the answer isn't. Check your working.", tone: "info" },
};
