import { ITEMS } from "../ml/engine";
import { understood } from "../ml/verdict";
import type { Attempt } from "../state/session";

export interface ItemSummary {
  itemId: string;
  topic: string;
  n: number;
  accuracy: number;
  understanding: number;
  lucky: number;
  confidentWrong: number;
  misconceptions: { key: string; name: string; count: number }[];
}

export interface ClassSummary {
  n: number;
  accuracy: number;
  understanding: number;
  luckyShare: number;
  /** Re-explanations after a counterexample, and how many were judged sound. */
  repairAttempts: number;
  repaired: number;
  confidentWrong: Attempt[];
  items: ItemSummary[];
  misconceptions: { itemId: string; key: string; name: string; count: number }[];
}

export function summarize(attempts: Attempt[]): ClassSummary {
  const n = attempts.length;
  const pct = (k: number, d: number) => (d ? k / d : 0);
  const items: ItemSummary[] = [];
  const mis = new Map<string, { itemId: string; key: string; name: string; count: number }>();
  for (const item of ITEMS) {
    const a = attempts.filter((x) => x.itemId === item.id);
    if (!a.length) continue;
    const local = new Map<string, number>();
    for (const x of a) {
      // "Irrelevant" (an unrelated method) is not a named rule a teacher can re-teach; it still counts against understanding.
      if (!x.misconception || x.misconception === "Irrelevant") continue;
      local.set(x.misconception, (local.get(x.misconception) ?? 0) + 1);
      const k = `${item.id}:${x.misconception}`;
      const cur = mis.get(k) ?? { itemId: item.id, key: x.misconception, name: item.misconceptions[x.misconception]?.name ?? x.misconception, count: 0 };
      cur.count += 1;
      mis.set(k, cur);
    }
    items.push({
      itemId: item.id,
      topic: item.topic,
      n: a.length,
      accuracy: pct(a.filter((x) => x.isCorrect).length, a.length),
      understanding: pct(a.filter((x) => understood(x.verdict)).length, a.length),
      lucky: a.filter((x) => x.verdict === "lucky").length,
      confidentWrong: a.filter((x) => x.verdict === "confident-misconception").length,
      misconceptions: [...local.entries()]
        .map(([key, count]) => ({ key, name: item.misconceptions[key]?.name ?? key, count }))
        .sort((p, q) => q.count - p.count),
    });
  }
  return {
    n,
    accuracy: pct(attempts.filter((x) => x.isCorrect).length, n),
    understanding: pct(attempts.filter((x) => understood(x.verdict)).length, n),
    luckyShare: pct(attempts.filter((x) => x.verdict === "lucky").length, attempts.filter((x) => x.isCorrect).length),
    repairAttempts: attempts.filter((x) => x.repaired !== null && x.repaired !== undefined).length,
    repaired: attempts.filter((x) => x.repaired === true).length,
    confidentWrong: attempts.filter((x) => x.verdict === "confident-misconception" && x.misconception !== "Irrelevant"),
    items,
    misconceptions: [...mis.values()].sort((p, q) => q.count - p.count),
  };
}
