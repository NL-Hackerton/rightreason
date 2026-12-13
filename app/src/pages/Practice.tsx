import { useEffect, useMemo, useRef, useState } from "react";
import probesData from "../content/probes.json";
import type { CheckItem, Item, Probe, ProbeBank } from "../content/types";
import { AnswerChoices, ChoiceList } from "../components/ChoiceList";
import { RichText, Tex } from "../components/Tex";
import { engine, ITEMS } from "../ml/engine";
import { VERDICT_TEXT, verdictOf, type Diagnosis, type VerdictKind } from "../ml/verdict";
import { saveAttempt, type Attempt } from "../state/session";

const BANK = probesData as unknown as ProbeBank;

export const CONFIDENCE = [
  { value: 1, label: "Guessed" },
  { value: 2, label: "Unsure" },
  { value: 3, label: "Fairly sure" },
  { value: 4, label: "Certain" },
];

export interface Prefill {
  answer: string;
  confidence: number;
  explanation: string;
}

type Step = "answer" | "thinking" | "clarify" | "verdict" | "probe" | "explain" | "reexplain" | "check" | "done";

function misconceptionName(item: Item, key: string | null): string | null {
  if (!key) return null;
  return item.misconceptions[key]?.name ?? key;
}

/** Misconception to test: the diagnosed one; for an unexplained wrong answer, the one its option usually signals;
 *  for an unexplained right answer, the one the model suspects (offered as an optional check, not a verdict). */
function targetMisconception(item: Item, d: Diagnosis, answerKey: string): string | null {
  if (d.reason === "misconception" && d.misconception && BANK.probes[`${item.id}:${d.misconception}`]) return d.misconception;
  if (d.suspected && BANK.probes[`${item.id}:${d.suspected}`]) return d.suspected;
  if (!d.isCorrect) {
    const tag = item.choices.find((c) => c.key === answerKey)?.misconception;
    if (tag && BANK.probes[`${item.id}:${tag}`]) return tag;
  }
  return null;
}

export function PracticeItem({ item, index, total, prefill, onNext }: {
  item: Item;
  index: number;
  total: number;
  prefill?: Prefill;
  onNext: () => void;
}) {
  const [answer, setAnswer] = useState<string | null>(prefill?.answer ?? null);
  const [confidence, setConfidence] = useState<number | null>(prefill?.confidence ?? null);
  const [text, setText] = useState(prefill?.explanation ?? "");
  const [extra, setExtra] = useState("");
  const [step, setStep] = useState<Step>("answer");
  const [diag, setDiag] = useState<Diagnosis | null>(null);
  const [verdict, setVerdict] = useState<VerdictKind | null>(null);
  const [target, setTarget] = useState<string | null>(null);
  const [probeAnswer, setProbeAnswer] = useState<string | null>(null);
  const [checkAnswer, setCheckAnswer] = useState<string | null>(null);
  const [retell, setRetell] = useState("");
  const [retellResult, setRetellResult] = useState<"sound" | "not-yet" | null>(null);
  const attempt = useRef<Attempt | null>(null);
  const headingRef = useRef<HTMLHeadingElement>(null);
  const doneRef = useRef<HTMLParagraphElement>(null);

  useEffect(() => {
    (step === "done" ? doneRef.current : headingRef.current)?.focus();
  }, [step]);

  const probe: Probe | null = target ? BANK.probes[`${item.id}:${target}`] ?? null : null;
  const stretch: CheckItem | null = BANK.stretch[item.id] ?? null;
  const nudge = BANK.neither[item.id];

  async function diagnose(explanation: string, allowClarify: boolean) {
    if (!answer || !confidence) return;
    setStep("thinking");
    const d = await engine.diagnose(item, answer, explanation);
    if (d.abstain && allowClarify) {
      setDiag(d);
      setStep("clarify");
      return;
    }
    const v = verdictOf(d, confidence);
    const t = targetMisconception(item, d, answer);
    setDiag(d);
    setVerdict(v);
    setTarget(t);
    attempt.current = {
      itemId: item.id, answerKey: answer, isCorrect: d.isCorrect, confidence, explanation,
      verdict: v, misconception: d.reason === "misconception" ? d.misconception : null, source: d.source,
      probeCorrect: null, checkCorrect: null, repaired: null, at: Date.now(),
    };
    saveAttempt(attempt.current);
    setStep("verdict");
  }

  function record(patch: Partial<Attempt>) {
    if (!attempt.current) return;
    attempt.current = { ...attempt.current, ...patch };
    saveAttempt(attempt.current);
  }

  const canSubmit = !!answer && !!confidence && text.trim().length >= 3;
  const vt = verdict ? VERDICT_TEXT[verdict] : null;
  const misName = diag ? misconceptionName(item, diag.reason === "misconception" ? diag.misconception : null) : null;

  const followUp: CheckItem | null = probe ? null : stretch;

  return (
    <article className="card" aria-labelledby={`h-${item.id}`}>
      <div className="card-meta">
        <span>Question {index + 1} of {total}</span>
        <span className="topic">{item.topic}</span>
      </div>
      <h2 id={`h-${item.id}`} className="stem" tabIndex={-1} ref={step === "answer" ? headingRef : undefined}>
        <RichText text={item.stem} />
      </h2>

      <ChoiceList name={`a-${item.id}`} choices={item.choices} value={answer} onChange={setAnswer} disabled={step !== "answer"} />

      <fieldset className="confidence" disabled={step !== "answer"}>
        <legend>How sure are you?</legend>
        <div className="seg">
          {CONFIDENCE.map((c) => (
            <label key={c.value} className={confidence === c.value ? "seg-on" : ""}>
              <input type="radio" name={`c-${item.id}`} value={c.value} checked={confidence === c.value} onChange={() => setConfidence(c.value)} />
              {c.label}
            </label>
          ))}
        </div>
      </fieldset>

      <label className="why">
        <span>Why? Explain your answer in a sentence.</span>
        <textarea
          value={text}
          onChange={(e) => setText(e.target.value)}
          disabled={step !== "answer"}
          rows={2}
          maxLength={400}
          placeholder="e.g. I worked out ... because ..."
        />
      </label>

      {step === "answer" && (
        <button className="btn primary" disabled={!canSubmit} onClick={() => diagnose(text, true)}>
          Check my reasoning
        </button>
      )}

      {step === "thinking" && <p className="muted" role="status">Reading your reasoning…</p>}

      {step === "clarify" && (
        <section className="panel" aria-live="polite">
          <h3 tabIndex={-1} ref={headingRef}>Tell us a little more</h3>
          <p>We couldn't quite tell how you got your answer. {nudge?.prompt}</p>
          <textarea value={extra} onChange={(e) => setExtra(e.target.value)} rows={2} maxLength={400} aria-label="More explanation" />
          <div className="row">
            <button className="btn primary" disabled={extra.trim().length < 3} onClick={() => diagnose(`${text} ${extra}`, false)}>
              Check again
            </button>
            <button className="btn" onClick={() => diagnose(text, false)}>Skip</button>
          </div>
        </section>
      )}

      {step !== "answer" && step !== "thinking" && step !== "clarify" && diag && vt && verdict && (
        <section className={`panel verdict tone-${vt.tone}`} aria-live="polite">
          <h3 tabIndex={-1} ref={step === "verdict" ? headingRef : undefined}>{vt.title}</h3>
          <p>{vt.body}</p>
          <ul className="facts">
            <li><strong>Answer:</strong> {diag.isCorrect ? "correct" : "not correct"}</li>
            <li>
              <strong>Reasoning:</strong>{" "}
              {diag.reason === "correct" ? "sound" : diag.reason === "misconception" ? misName : "not enough to tell"}
            </li>
            <li><strong>Your confidence:</strong> {CONFIDENCE.find((c) => c.value === confidence)?.label}</li>
          </ul>
          <p className="fine">
            {diag.source === "model"
              ? `Judged by the on-device model (${diag.certainty >= 0.9 ? "high" : diag.certainty >= 0.7 ? "medium" : "low"} certainty).`
              : diag.source === "rules"
                ? "Judged by keyword rules that match common ways of describing this reasoning."
                : "Judged from your answer only."}
          </p>
          {step === "verdict" && probe && diag.reason === "misconception" && (
            <>
              <p className="rule"><strong>The rule we spotted:</strong> {probe.rule}</p>
              <button className="btn primary" onClick={() => setStep("probe")}>Test the rule on a new question</button>
            </>
          )}
          {step === "verdict" && probe && diag.reason !== "misconception" && (
            <>
              <p className="hint"><strong>Think about:</strong> {nudge?.prompt}</p>
              <button className="btn primary" onClick={() => setStep("probe")}>Try a quick check</button>
            </>
          )}
          {step === "verdict" && !probe && verdict !== "unexplained" && verdict !== "unclear-wrong" && followUp && (
            <button className="btn primary" onClick={() => setStep("check")}>Try a harder one</button>
          )}
          {step === "verdict" && !probe && (verdict === "unexplained" || verdict === "unclear-wrong") && (
            <>
              <p className="hint"><strong>Think about:</strong> {nudge?.prompt} <span className="muted">Hint: {nudge?.hint}</span></p>
              {followUp && <button className="btn" onClick={() => setStep("check")}>Try a similar question</button>}
              <button className="btn" onClick={onNext}>Next question</button>
            </>
          )}
        </section>
      )}

      {probe && (step === "probe" || step === "explain" || step === "reexplain" || step === "check" || step === "done") && (
        <section className="panel probe">
          <h3 tabIndex={-1} ref={step === "probe" ? headingRef : undefined}>Does the rule still work?</h3>
          <p className="stem-sm"><RichText text={probe.stem} /></p>
          <AnswerChoices
            name={`p-${item.id}`}
            choices={probe.choices}
            answered={probeAnswer}
            onSubmit={(k) => {
              setProbeAnswer(k);
              record({ probeCorrect: !!probe.choices.find((c) => c.key === k)?.correct });
              setStep("explain");
            }}
          />
          {step !== "probe" && (
            <div aria-live="polite">
              <h4 className="sr-only" tabIndex={-1} ref={step === "explain" ? headingRef : undefined}>What happened</h4>
              {probe.choices.find((c) => c.key === probeAnswer)?.correct && (
                <p className="good-note">Correct. This is exactly where a common shortcut breaks:</p>
              )}
              <p className="reveal">{probe.reveal}</p>
              <p><strong>The idea that always works:</strong> {probe.explain}</p>
              {step === "explain" && (
                <button className="btn primary" onClick={() => setStep("reexplain")}>Explain the first question again</button>
              )}
            </div>
          )}
        </section>
      )}

      {probe && (step === "reexplain" || ((step === "check" || step === "done") && retellResult)) && (
        <section className="panel">
          <h3 tabIndex={-1} ref={step === "reexplain" ? headingRef : undefined}>In your own words</h3>
          <p>
            Back to the first question: <RichText text={item.stem} /> The answer is{" "}
            <Tex tex={item.choices.find((c) => c.correct)!.tex} />. Explain why, using the idea that always works.
          </p>
          <textarea
            value={retell}
            onChange={(e) => setRetell(e.target.value)}
            rows={2}
            maxLength={400}
            disabled={step !== "reexplain" || retellResult !== null}
            aria-label="Explain the first question again"
          />
          {step === "reexplain" && retellResult === null && (
            <div className="row">
              <button
                className="btn primary"
                disabled={retell.trim().length < 3}
                onClick={async () => {
                  const correctKey = item.choices.find((c) => c.correct)!.key;
                  const d = await engine.diagnose(item, correctKey, retell, { rulesFirst: false });
                  const ok = d.reason === "correct" && !d.abstain;
                  setRetellResult(ok ? "sound" : "not-yet");
                  record({ repaired: ok });
                }}
              >
                Check my new reasoning
              </button>
              <button className="btn" onClick={() => setStep("check")}>Skip</button>
            </div>
          )}
          {retellResult === "sound" && <p className="good-note" aria-live="polite">That reasoning holds up. The faulty rule has been replaced.</p>}
          {retellResult === "not-yet" && <p aria-live="polite">Not quite yet. {nudge?.hint}</p>}
          {step === "reexplain" && retellResult !== null && (
            <button className="btn primary" onClick={() => setStep("check")}>One more to check</button>
          )}
        </section>
      )}

      {(step === "check" || step === "done") && (probe?.check ?? followUp) && (
        <CheckPanel
          id={item.id}
          check={(probe?.check ?? followUp)!}
          value={checkAnswer}
          focusRef={step === "check" ? headingRef : undefined}
          doneRef={step === "done" ? doneRef : undefined}
          onAnswer={(k, ok) => {
            setCheckAnswer(k);
            record({ checkCorrect: ok });
            setStep("done");
          }}
          done={step === "done"}
        />
      )}

      {step === "done" && (
        <button className="btn primary next" onClick={onNext}>
          {index + 1 < total ? "Next question" : "See summary"}
        </button>
      )}
    </article>
  );
}

function CheckPanel({ id, check, value, onAnswer, done, focusRef, doneRef }: {
  id: string;
  check: CheckItem;
  value: string | null;
  onAnswer: (key: string, ok: boolean) => void;
  done: boolean;
  focusRef?: React.Ref<HTMLHeadingElement>;
  doneRef?: React.Ref<HTMLParagraphElement>;
}) {
  return (
    <section className="panel">
      <h3 tabIndex={-1} ref={focusRef}>Check</h3>
      <p className="stem-sm"><RichText text={check.stem} /></p>
      <AnswerChoices
        name={`k-${id}`}
        choices={check.choices}
        answered={value}
        onSubmit={(k) => onAnswer(k, !!check.choices.find((c) => c.key === k)?.correct)}
      />
      {done && <p aria-live="polite" tabIndex={-1} ref={doneRef}>{check.why}</p>}
    </section>
  );
}

export function Practice({ prefillFirst, onFinish }: { prefillFirst?: Prefill; onFinish: () => void }) {
  const [i, setI] = useState(0);
  const items = useMemo(() => ITEMS, []);
  const item = items[i];
  return (
    <div className="practice">
      <div className="progress" aria-hidden="true">
        <div style={{ width: `${(100 * i) / items.length}%` }} />
      </div>
      <PracticeItem
        key={item.id}
        item={item}
        index={i}
        total={items.length}
        prefill={i === 0 ? prefillFirst : undefined}
        onNext={() => (i + 1 < items.length ? setI(i + 1) : onFinish())}
      />
    </div>
  );
}
