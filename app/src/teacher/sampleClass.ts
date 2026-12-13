// An illustrative, fully synthetic class of 30 students used to demonstrate the teacher view.
// Rates are invented for the demo; they are not measurements.
import { ITEMS } from "../ml/engine";
import { verdictOf, type ReasonKind } from "../ml/verdict";
import type { Attempt } from "../state/session";

function rng(seed: number) {
  let s = seed >>> 0;
  return () => {
    s = (s * 1664525 + 1013904223) >>> 0;
    return s / 2 ** 32;
  };
}

export const SAMPLE_NAMES = Array.from({ length: 30 }, (_, i) => `Student ${String(i + 1).padStart(2, "0")}`);

export function sampleClass(): (Attempt & { student: string })[] {
  const r = rng(2026);
  const repairRng = rng(7);
  const out: (Attempt & { student: string })[] = [];
  const t0 = Date.UTC(2026, 11, 14, 9, 0);
  ITEMS.forEach((item, qi) => {
    const misKeys = Object.keys(item.misconceptions);
    const luckyKeys = misKeys.filter((k) => item.misconceptions[k].canGiveCorrect);
    SAMPLE_NAMES.forEach((student, si) => {
      const correct = r() < 0.72;
      let reason: ReasonKind;
      let mis: string | null = null;
      if (correct) {
        const u = r();
        if (u < 0.7) reason = "correct";
        else if (u < 0.8 && luckyKeys.length) {
          reason = "misconception";
          mis = luckyKeys[Math.floor(r() * luckyKeys.length)];
        } else reason = "neither";
      } else {
        const wrongWithTag = item.choices.filter((c) => !c.correct && c.misconception);
        if (r() < 0.65 && wrongWithTag.length) {
          reason = "misconception";
          mis = wrongWithTag[Math.floor(r() * wrongWithTag.length)].misconception ?? null;
        } else reason = "neither";
      }
      const confidence = 1 + Math.floor(r() * 4);
      const answerKey = correct
        ? item.choices.find((c) => c.correct)!.key
        : (item.choices.find((c) => !c.correct && c.misconception === mis) ?? item.choices.find((c) => !c.correct))!.key;
      const verdict = verdictOf({ isCorrect: correct, reason, misconception: mis, certainty: 1, source: "model", abstain: false, suspected: null }, confidence);
      out.push({
        student, itemId: item.id, answerKey, isCorrect: correct, confidence, explanation: "", verdict,
        misconception: reason === "misconception" ? mis : null, source: "model", probeCorrect: null, checkCorrect: null,
        repaired: reason === "misconception" ? repairRng() < 0.6 : null,
        at: t0 + (qi * 30 + si) * 1000,
      });
    });
  });
  return out;
}
