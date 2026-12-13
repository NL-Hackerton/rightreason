import evaluation from "../content/evaluation.json";

interface Metrics {
  rows: number;
  category_accuracy: number;
  category_macro_f1: number;
  joint_map_at_3: number;
  flawed_correct_precision: number;
  flawed_correct_recall: number;
  true_misconception_precision: number;
  true_misconception_recall: number;
}

interface Evaluation {
  protocol: { map_rows: number; map_rows_app_templates: number; synthetic_rows: number };
  E1: Metrics;
  E2: { all_15_questions: Metrics; app_8_templates: Metrics };
  E3: Record<string, Metrics>;
  E4: { mean_category_accuracy: number; mean_category_macro_f1: number };
  E5: { threshold: number; coverage: number; flawed_precision: number; flawed_recall: number }[];
  E6: { overall_mae: number; class_size: number };
  E1_shipped: {
    coverage_without_follow_up: number;
    covered: Metrics;
    lucky_verdicts: number;
    lucky_verdicts_true_label_share: Record<string, number>;
  };
}

const ev = evaluation as unknown as Evaluation;
const p = (x: number) => `${(Math.round(x * 1000) / 10).toFixed(1)}%`;
const f = (x: number) => x.toFixed(3);

const BASELINE_NAMES: Record<string, string> = {
  majority_from_synthetic: "Most common label",
  keyword_rules: "Keyword rules (app fallback)",
  tfidf_only_synthetic: "Word/character features only",
  embedding_only_synthetic: "Sentence embedding only",
  synthetic_round1_only: "Shipped features, first synthetic round only",
};

export function About() {
  const rows: [string, Metrics][] = [
    ["RightReason (shipped model)", ev.E1],
    ...Object.entries(ev.E3).map(([k, m]) => [BASELINE_NAMES[k] ?? k, m] as [string, Metrics]),
    ["Upper bound: trained on real MAP data", ev.E2.app_8_templates],
  ];
  return (
    <div className="about">
      <h1>How it was tested</h1>
      <p className="lead">
        The model that runs in this app was trained only on {ev.protocol.synthetic_rows.toLocaleString()} synthetic
        explanations that we generated from written descriptions of each faulty rule. It was then tested on{" "}
        {ev.protocol.map_rows_app_templates.toLocaleString()} real explanations written by students for the same eight
        question types, from the public MAP dataset (Eedi, Vanderbilt University, The Learning Agency). None of the real
        explanations were used for training.
      </p>
      <table className="grid">
        <caption>Real student explanations, 8 question types</caption>
        <thead>
          <tr>
            <th scope="col">Model</th>
            <th scope="col">Category accuracy</th>
            <th scope="col">Macro-F1</th>
            <th scope="col">MAP@3</th>
            <th scope="col">“Right answer, flawed reason” precision / recall</th>
          </tr>
        </thead>
        <tbody>
          {rows.map(([name, m]) => (
            <tr key={name}>
              <th scope="row">{name}</th>
              <td>{p(m.category_accuracy)}</td>
              <td>{f(m.category_macro_f1)}</td>
              <td>{f(m.joint_map_at_3)}</td>
              <td>{p(m.flawed_correct_precision)} / {p(m.flawed_correct_recall)}</td>
            </tr>
          ))}
        </tbody>
      </table>
      <h2>Careful before saying “shaky reason”</h2>
      <p>
        Telling a student with a correct answer that their reason is faulty should be rare and well founded. In the app,
        that verdict needs either a keyword rule that names the faulty rule or at least 80% model probability; otherwise
        the student is asked to explain one step, and below 50% certainty on any label the app asks instead of labelling.
        With these guards, the app gave {p(ev.E1_shipped.coverage_without_follow_up)} of real explanations a verdict
        straight away ({p(ev.E1_shipped.covered.category_accuracy)} correct at category level). Of its{" "}
        {ev.E1_shipped.lucky_verdicts} “right answer, shaky reason” verdicts,{" "}
        {Math.round(100 * (ev.E1_shipped.lucky_verdicts_true_label_share.True_Misconception ?? 0))}% were rated by human experts as a
        misconception, {Math.round(100 * (ev.E1_shipped.lucky_verdicts_true_label_share.True_Neither ?? 0))}% as an explanation that did
        not justify the answer, and {Math.round(100 * (ev.E1_shipped.lucky_verdicts_true_label_share.True_Correct ?? 0))}% as sound
        reasoning.
      </p>
      <p>How the certainty threshold trades coverage for precision (model alone):</p>
      <table className="grid">
        <thead>
          <tr><th scope="col">Certainty needed</th><th scope="col">Answers labelled</th><th scope="col">Flawed-reason precision</th><th scope="col">Recall</th></tr>
        </thead>
        <tbody>
          {ev.E5.map((r) => (
            <tr key={r.threshold}>
              <th scope="row">{r.threshold === 0 ? "none" : `≥ ${r.threshold}`}</th>
              <td>{p(r.coverage)}</td>
              <td>{p(r.flawed_precision)}</td>
              <td>{p(r.flawed_recall)}</td>
            </tr>
          ))}
        </tbody>
      </table>
      <h2>Class-level estimate</h2>
      <p>
        For random classes of {ev.E6.class_size} real students, the predicted share of “right answer, sound reason” was on
        average {(Math.round(ev.E6.overall_mae * 1000) / 10).toFixed(1)} percentage points away from the true share.
      </p>
      <h2>Limits</h2>
      <ul>
        <li>MAP covers UK students and 15 questions; results may differ elsewhere.</li>
        <li>Confidence ratings are not in MAP, so their effect is untested; a classroom pilot is planned.</li>
        <li>Some explanations are ambiguous even for human raters; the app avoids labelling students when unsure.</li>
      </ul>
      <p className="fine">Full method, code and numbers: see the GitHub repository.</p>
    </div>
  );
}
