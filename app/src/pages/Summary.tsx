import { useMemo } from "react";
import { ITEMS } from "../ml/engine";
import { understood, VERDICT_TEXT } from "../ml/verdict";
import { loadAttempts } from "../state/session";

export function Summary({ since, onTeacher, onRestart }: { since: number; onTeacher: () => void; onRestart: () => void }) {
  const attempts = useMemo(() => loadAttempts().filter((a) => a.at >= since), [since]);
  const correct = attempts.filter((a) => a.isCorrect).length;
  const und = attempts.filter((a) => understood(a.verdict)).length;
  return (
    <div className="card">
      <h1>Your check</h1>
      <section className="pair">
        <div><span className="big">{correct}/{attempts.length}</span><span>answers correct</span></div>
        <div className="accent"><span className="big">{und}/{attempts.length}</span><span>correct with a sound reason</span></div>
      </section>
      <ul className="facts">
        {attempts.map((a) => {
          const item = ITEMS.find((i) => i.id === a.itemId);
          return (
            <li key={a.at}>
              <strong>{item?.topic}:</strong> {VERDICT_TEXT[a.verdict].title}
              {a.probeCorrect !== null && (a.probeCorrect ? " · passed the counterexample" : " · the counterexample caught it")}
            </li>
          );
        })}
      </ul>
      <div className="row">
        <button className="btn primary" onClick={onTeacher}>Open the class view</button>
        <button className="btn" onClick={onRestart}>Start again</button>
      </div>
    </div>
  );
}
