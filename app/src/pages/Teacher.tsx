import { useMemo, useState } from "react";
import { engine, ITEMS } from "../ml/engine";
import { verdictOf } from "../ml/verdict";
import { clearAttempts, loadAttempts, type Attempt } from "../state/session";
import { summarize } from "../teacher/aggregate";
import { sampleClass } from "../teacher/sampleClass";

type Source = "sample" | "mine" | "pasted";
type Row = Attempt & { student?: string };

const pct = (x: number) => `${Math.round(100 * x)}%`;

function parseCsv(text: string): string[][] {
  const rows: string[][] = [];
  let row: string[] = [];
  let cell = "";
  let quoted = false;
  for (let i = 0; i < text.length; i++) {
    const ch = text[i];
    if (quoted) {
      if (ch === '"' && text[i + 1] === '"') {
        cell += '"';
        i++;
      } else if (ch === '"') quoted = false;
      else cell += ch;
    } else if (ch === '"') quoted = true;
    else if (ch === ",") {
      row.push(cell);
      cell = "";
    } else if (ch === "\n" || ch === "\r") {
      if (ch === "\r" && text[i + 1] === "\n") i++;
      row.push(cell);
      if (row.some((c) => c.trim())) rows.push(row);
      row = [];
      cell = "";
    } else cell += ch;
  }
  row.push(cell);
  if (row.some((c) => c.trim())) rows.push(row);
  return rows;
}

const CSV_EXAMPLE = `student,item,answer,confidence,explanation
S1,neg-sub,A,4,"9 take 4 is 5 and they were negative so -5"
S2,frac-add,B,3,"1+2 is 3 and 4+3 is 7"
S3,frac-add,A,2,"I made both into twelfths, 3/12 + 8/12"`;

export function Teacher() {
  const [source, setSource] = useState<Source>("sample");
  const [mine, setMine] = useState<Row[]>(() => loadAttempts());
  const [pasted, setPasted] = useState<Row[]>([]);
  const [csv, setCsv] = useState("");
  const [busy, setBusy] = useState(false);
  const [csvError, setCsvError] = useState<string | null>(null);
  const sample = useMemo(() => sampleClass(), []);
  const rows = source === "sample" ? sample : source === "mine" ? mine : pasted;
  const s = useMemo(() => summarize(rows), [rows]);

  async function analyse() {
    setCsvError(null);
    const table = parseCsv(csv.trim());
    const header = table[0]?.map((h) => h.trim().toLowerCase()) ?? [];
    const col = (name: string) => header.indexOf(name);
    if (["item", "answer", "confidence", "explanation"].some((h) => col(h) < 0)) {
      setCsvError("The first line must contain the columns: student, item, answer, confidence, explanation.");
      return;
    }
    setBusy(true);
    const out: Row[] = [];
    const skipped: string[] = [];
    const CONF_WORDS: Record<string, number> = { guessed: 1, unsure: 2, "fairly sure": 3, certain: 4 };
    try {
      for (const [r, cells] of table.slice(1).entries()) {
        const line = r + 2;
        const itemId = cells[col("item")]?.trim().toLowerCase() ?? "";
        const item = ITEMS.find((it) => it.id === itemId);
        const answer = cells[col("answer")]?.trim().toUpperCase() ?? "";
        const rawConf = cells[col("confidence")]?.trim().toLowerCase() ?? "";
        const confidence = CONF_WORDS[rawConf] ?? Number(rawConf);
        if (!item) { skipped.push(`line ${line}: unknown item "${itemId}"`); continue; }
        if (!item.choices.some((c) => c.key === answer)) { skipped.push(`line ${line}: answer must be one of ${item.choices.map((c) => c.key).join(", ")}`); continue; }
        if (!Number.isInteger(confidence) || confidence < 1 || confidence > 4) { skipped.push(`line ${line}: confidence must be 1-4 or guessed/unsure/fairly sure/certain`); continue; }
        const explanation = cells[col("explanation")] ?? "";
        const d = await engine.diagnose(item, answer, explanation);
        out.push({
          student: col("student") >= 0 ? cells[col("student")] : `Row ${line}`,
          itemId: item.id, answerKey: answer, isCorrect: d.isCorrect, confidence, explanation,
          verdict: verdictOf(d, confidence), misconception: d.reason === "misconception" ? d.misconception : null,
          source: d.source, probeCorrect: null, checkCorrect: null, repaired: null, at: Date.now() + r,
        });
      }
    } finally {
      setBusy(false);
    }
    setPasted(out);
    setSource("pasted");
    if (skipped.length) {
      setCsvError(`${out.length} row(s) analysed, ${skipped.length} skipped. ${skipped.slice(0, 5).join("; ")}${skipped.length > 5 ? "; …" : ""}. Item ids: ${ITEMS.map((i) => i.id).join(", ")}.`);
    }
    if (!out.length && !skipped.length) setCsvError("No data rows found below the header line.");
  }

  const dueDate = new Date(Date.now() + 7 * 864e5).toLocaleDateString("en-GB", { weekday: "short", month: "short", day: "numeric" });

  return (
    <div className="teacher">
      <h1>Class view</h1>
      <div className="tabs" role="tablist" aria-label="Data source">
        {([["sample", "Sample class"], ["mine", "My answers on this device"], ["pasted", "Paste class data"]] as const).map(([k, label]) => (
          <button key={k} role="tab" aria-selected={source === k} className={source === k ? "tab on" : "tab"} onClick={() => setSource(k)}>
            {label}
          </button>
        ))}
      </div>

      {source === "sample" && <p className="note">Illustrative sample class (synthetic): 30 invented students × 8 questions. Use it to explore the view.</p>}
      {source === "mine" && (
        <p className="note">
          Answers from this browser only. {mine.length} saved.{" "}
          <button className="link" onClick={() => { clearAttempts(); setMine([]); }}>Clear</button>
        </p>
      )}
      {source === "pasted" && (
        <section className="panel">
          <p>Paste a CSV exported from a form. Everything is analysed in this browser; nothing is uploaded.</p>
          <textarea rows={6} value={csv} onChange={(e) => setCsv(e.target.value)} placeholder={CSV_EXAMPLE} aria-label="Class CSV" />
          <div className="row">
            <button className="btn primary" disabled={busy || !csv.trim()} onClick={analyse}>{busy ? "Analysing…" : "Analyse"}</button>
            <button className="btn" onClick={() => setCsv(CSV_EXAMPLE)}>Use example</button>
          </div>
          {csvError && <p className="error" role="alert">{csvError}</p>}
        </section>
      )}

      {rows.length === 0 ? (
        <p className="muted">No answers yet.</p>
      ) : (
        <>
          <section className="pair" aria-label="Accuracy compared with understanding">
            <div><span className="big">{pct(s.accuracy)}</span><span>answered correctly</span></div>
            <div className="accent"><span className="big">{pct(s.understanding)}</span><span>correct with sound reasoning</span></div>
            <div><span className="big">{pct(s.luckyShare)}</span><span>of correct answers rest on a faulty rule</span></div>
          </section>
          {s.repairAttempts > 0 && (
            <p className="muted">
              After a counterexample, {s.repaired} of {s.repairAttempts} re-explanations were judged sound (faulty rule replaced).
            </p>
          )}

          <h2>By question</h2>
          <table className="grid">
            <thead>
              <tr><th scope="col">Question</th><th scope="col">Correct</th><th scope="col">Understood</th><th scope="col">Gap</th><th scope="col">Most common rule</th></tr>
            </thead>
            <tbody>
              {s.items.map((it) => (
                <tr key={it.itemId}>
                  <th scope="row">{it.topic}</th>
                  <td>{pct(it.accuracy)}</td>
                  <td>{pct(it.understanding)}</td>
                  <td>
                    <span className="bar" aria-hidden="true"><span style={{ width: pct(Math.max(0, it.accuracy - it.understanding)) }} /></span>
                    {pct(Math.max(0, it.accuracy - it.understanding))}
                  </td>
                  <td>{it.misconceptions[0] ? `${it.misconceptions[0].name} (${it.misconceptions[0].count})` : "—"}</td>
                </tr>
              ))}
            </tbody>
          </table>

          <h2>Re-check plan</h2>
          <p className="muted">Confidently held errors are corrected more easily but tend to return after a week, so each rule below gets a short re-check on {dueDate}.</p>
          <ul className="plan">
            {s.misconceptions.slice(0, 6).map((m) => (
              <li key={`${m.itemId}:${m.key}`}>
                <strong>{m.name}</strong> — {m.count} student{m.count === 1 ? "" : "s"} ({ITEMS.find((i) => i.id === m.itemId)?.topic})
              </li>
            ))}
          </ul>

          {s.confidentWrong.length > 0 && (
            <>
              <h2>Confident but wrong</h2>
              <p className="muted">Students who were sure of a faulty rule. Worth a quick conversation.</p>
              <ul className="plan">
                {(s.confidentWrong as Row[]).slice(0, 8).map((a) => (
                  <li key={a.at}>{a.student ?? "This device"} · {ITEMS.find((i) => i.id === a.itemId)?.topic} · {a.misconception && ITEMS.find((i) => i.id === a.itemId)?.misconceptions[a.misconception]?.name}</li>
                ))}
              </ul>
            </>
          )}
        </>
      )}
    </div>
  );
}
