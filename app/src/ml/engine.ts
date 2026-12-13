// Main-thread facade: keyword rules answer immediately; the embedding model and classifier load in the
// background (Web Worker) and take over once ready. The decision logic is mirrored in eval/evaluate.py
// (E1_shipped) so the reported numbers describe exactly what this function does.
import itemsData from "../content/items.json";
import rulesData from "../content/rules.json";
import type { Item, KeywordRule } from "../content/types";
import { Classifier } from "./classifier";
import { applyRules } from "./rules";
import { parseLabel, type Diagnosis } from "./verdict";

export const ITEMS = itemsData.items as unknown as Item[];
const RULES = (rulesData as unknown as { rules: Record<string, KeywordRule[]> }).rules;

/** Below this top-label probability the app asks for a clearer explanation instead of diagnosing (E5). */
export const ABSTAIN_THRESHOLD = 0.5;
/** A model-only "right answer, faulty rule" verdict needs this much probability on faulty-rule labels (E1_shipped). */
export const LUCKY_THRESHOLD = 0.8;

export type ModelStatus = { state: "loading"; loaded: number; total: number } | { state: "ready" } | { state: "failed"; error: string };

type WorkerMsg =
  | { type: "progress"; loaded: number; total: number }
  | { type: "ready" }
  | { type: "failed"; error: string }
  | { type: "embedding"; id: number; vector?: number[]; error?: string };

type Listener = (s: ModelStatus) => void;

export interface DiagnoseOptions {
  /** Check number-free keyword phrasings of faulty rules before the model (default true). Off when a student
   *  re-explains after a counterexample, because a good re-explanation often names the old rule to reject it. */
  rulesFirst?: boolean;
}

class Engine {
  status: ModelStatus = { state: "loading", loaded: 0, total: 0 };
  private worker: Worker | null = null;
  private classifier: Classifier | null = null;
  private workerReady = false;
  private nextId = 1;
  private pending = new Map<number, (v: number[] | null) => void>();
  private listeners = new Set<Listener>();
  private started = false;

  start(): void {
    if (this.started) return;
    this.started = true;
    const base = new URL(import.meta.env.BASE_URL, document.baseURI).href;
    Classifier.load(`${base}model/`)
      .then((c) => {
        this.classifier = c;
        this.maybeReady();
      })
      .catch((e) => this.fail(String(e)));
    try {
      this.worker = new Worker(new URL("./embedder.worker.ts", import.meta.url), { type: "module" });
      this.worker.onmessage = (ev: MessageEvent<WorkerMsg>) => this.onMessage(ev.data);
      this.worker.onerror = (ev) => this.fail(ev.message || "worker error");
      this.worker.postMessage({ type: "init", modelBase: `${base}models/`, wasmBase: `${base}ort/` });
    } catch (e) {
      this.fail(String(e));
    }
  }

  subscribe(fn: Listener): () => void {
    this.listeners.add(fn);
    fn(this.status);
    return () => this.listeners.delete(fn);
  }

  private set(s: ModelStatus) {
    this.status = s;
    for (const fn of this.listeners) fn(s);
  }

  private fail(error: string) {
    this.workerReady = false;
    // Release anything waiting for an embedding so callers fall back to keyword rules.
    for (const cb of this.pending.values()) cb(null);
    this.pending.clear();
    if (this.status.state !== "failed") this.set({ state: "failed", error });
  }

  private maybeReady() {
    if (this.classifier && this.workerReady) this.set({ state: "ready" });
  }

  private onMessage(msg: WorkerMsg) {
    if (msg.type === "progress") {
      if (this.status.state === "loading") this.set({ state: "loading", loaded: msg.loaded, total: msg.total });
    } else if (msg.type === "ready") {
      this.workerReady = true;
      this.maybeReady();
    } else if (msg.type === "failed") {
      this.fail(msg.error);
    } else {
      const cb = this.pending.get(msg.id);
      this.pending.delete(msg.id);
      cb?.(msg.error || !msg.vector ? null : msg.vector);
    }
  }

  private embed(text: string): Promise<number[] | null> {
    const worker = this.worker;
    if (!worker || !this.workerReady) return Promise.resolve(null);
    const id = this.nextId++;
    // Executor form (not Promise.withResolvers) keeps the app working on older Safari/iPadOS.
    return new Promise((resolve) => {
      this.pending.set(id, resolve);
      worker.postMessage({ type: "embed", id, text });
    });
  }

  async diagnose(item: Item, answerKey: string, text: string, { rulesFirst = true }: DiagnoseOptions = {}): Promise<Diagnosis> {
    const isCorrect = !!item.choices.find((c) => c.key === answerKey)?.correct;
    const trimmed = text.trim();
    if (trimmed.length < 3) {
      return { isCorrect, reason: "neither", misconception: null, certainty: 1, source: "answer", abstain: false, suspected: null };
    }
    // 1. Right answer + a general (number-free) phrasing of a faulty rule: the most precise signal for
    //    "right answer, wrong rule" (E1_shipped).
    if (rulesFirst && isCorrect) {
      const g = applyRules(RULES[item.id], trimmed, answerKey, { numberFree: true });
      if (g.matched && g.label !== "Correct" && g.label !== "Neither") {
        return { isCorrect, reason: "misconception", misconception: g.label, certainty: 1, source: "rules", abstain: false, suspected: null };
      }
    }
    // 2. The model.
    let modelGuess: Diagnosis | null = null;
    if (this.status.state === "ready" && this.classifier) {
      try {
        const vec = await this.embed(trimmed);
        if (vec) {
          const p = this.classifier.predict(trimmed, vec, item.template, isCorrect);
          const parsed = parseLabel(p.label);
          modelGuess = { ...parsed, isCorrect, certainty: p.proba, source: "model", abstain: p.proba < ABSTAIN_THRESHOLD, suspected: null };
          if (isCorrect && parsed.reason === "misconception") {
            const mass = p.ranked.filter((x) => x.label.startsWith("True_Misconception")).reduce((s, x) => s + x.proba, 0);
            if (mass < LUCKY_THRESHOLD) {
              // Too uncertain to tell a correct student their rule is faulty: treat as unexplained, keep the suspicion.
              modelGuess = { ...modelGuess, reason: "neither", misconception: null, suspected: parsed.misconception };
            }
          }
          if (!modelGuess.abstain) return modelGuess;
        }
      } catch {
        modelGuess = null;
      }
    }
    // 3. Model unsure or unavailable: any keyword rule (including number-specific ones) may decide;
    //    otherwise the student is asked to explain more.
    const r = applyRules(RULES[item.id], trimmed, answerKey);
    if (r.matched && r.label === "Correct") return { isCorrect, reason: "correct", misconception: null, certainty: 1, source: "rules", abstain: false, suspected: null };
    if (r.matched && r.label !== "Neither") return { isCorrect, reason: "misconception", misconception: r.label, certainty: 1, source: "rules", abstain: false, suspected: null };
    if (modelGuess) return modelGuess;
    return { isCorrect, reason: "neither", misconception: null, certainty: 0, source: "rules", abstain: !r.matched, suspected: null };
  }
}

export const engine = new Engine();
