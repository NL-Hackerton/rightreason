// Attempt log kept only in this browser (localStorage). Nothing is sent anywhere.
import type { VerdictKind } from "../ml/verdict";

export interface Attempt {
  itemId: string;
  answerKey: string;
  isCorrect: boolean;
  confidence: number;
  explanation: string;
  verdict: VerdictKind;
  misconception: string | null;
  source: "model" | "rules" | "answer";
  probeCorrect: boolean | null;
  checkCorrect: boolean | null;
  /** After the counterexample, the student's re-explanation of the original question was judged sound. */
  repaired: boolean | null;
  at: number;
}

const KEY = "rightreason.attempts.v1";

export function loadAttempts(): Attempt[] {
  try {
    const raw = localStorage.getItem(KEY);
    const parsed: unknown = raw ? JSON.parse(raw) : [];
    return Array.isArray(parsed) ? (parsed as Attempt[]) : [];
  } catch {
    return [];
  }
}

export function saveAttempt(a: Attempt): void {
  const all = loadAttempts();
  const i = all.findIndex((x) => x.at === a.at);
  if (i >= 0) all[i] = a;
  else all.push(a);
  localStorage.setItem(KEY, JSON.stringify(all));
}

export function clearAttempts(): void {
  localStorage.removeItem(KEY);
}
