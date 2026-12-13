import { RichText } from "../components/Tex";

export const DEMO_PREFILL = {
  answer: "A",
  confidence: 4,
  explanation: "9 - 4 = 5 and both numbers are negative so I put a minus in front",
};

export function Home({ onStart, onDemo }: { onStart: () => void; onDemo: () => void }) {
  return (
    <div className="home">
      <section className="hero">
        <p className="eyebrow">Formative check for ages 11–14</p>
        <h1>Right answer. Right reason?</h1>
        <p className="lead">
          A correct answer can hide a broken rule. RightReason reads the one-sentence reason behind each answer, spots
          the faulty rule, and hands back a question where that rule fails, so the student sees it break for themselves.
        </p>
        <div className="row">
          <button className="btn primary" onClick={onStart}>Start the 8-question check</button>
          <button className="btn" onClick={onDemo}>See a 30-second example</button>
        </div>
        <p className="fine">No account. Runs entirely in your browser; nothing you type is uploaded.</p>
      </section>

      <section className="how">
        <h2>How it works</h2>
        <ol className="steps">
          <li><strong>Answer, rate, explain.</strong> Pick an option, say how sure you are, and write why.</li>
          <li><strong>Reason check.</strong> An on-device model labels the reason as sound, unclear, or a named faulty rule.</li>
          <li><strong>Break the rule.</strong> A counterexample where the faulty rule gives the wrong answer, then the idea that always works.</li>
          <li><strong>Class view.</strong> Teachers see accuracy next to understanding, and which rules to re-check next week.</li>
        </ol>
      </section>

      <section className="example">
        <h2>Why accuracy is not enough</h2>
        <p>
          <RichText text={"A student answers \\((-9) - (-4) = -5\\). Correct. Their reason: “9 − 4 = 5 and the numbers are negative, so I put a minus in front.”"} />
        </p>
        <p>
          <RichText text={"Same rule on \\((-4) - (-9)\\) gives \\(-5\\). The answer is \\(5\\). A right-or-wrong score would never notice."} />
        </p>
      </section>
    </div>
  );
}
