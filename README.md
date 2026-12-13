# RightReason

**Right answer. Right reason?** A formative check for 11–14 year-olds that reads the one-sentence reason behind each multiple-choice answer, spots the faulty rule behind it (even when the answer is correct), and hands back a counterexample where that rule breaks. Everything runs in the browser: no account, no API key, nothing uploaded.

- **Live prototype:** https://nl-hackerton.github.io/rightreason/
- **30-second example:** https://nl-hackerton.github.io/rightreason/#/demo
- **Demo video (1:50):** https://youtu.be/Lr5jilX4-ME
- Built for [ConstructEd 2026](https://constructed-2026.devpost.com/).

![Student flow: a correct answer with a faulty reason, followed by a counterexample](docs/screenshots/student-flow.png)

## The problem

In the public MAP dataset (36,696 explanations written by real students for 15 diagnostic maths questions and coded by experts), **27.7% of the students who chose the correct option could not give a correct reason** for it. On a decimal-comparison question, 71.8% of students answered correctly but only 40.9% explained it soundly. A right-or-wrong score treats these students as finished, and the faulty rule survives to the next topic.

Example: a student answers (−9) − (−4) = −5 and writes "9 − 4 = 5 and the numbers are negative, so I put a minus in front." Correct. The same rule on (−4) − (−9) gives −5; the answer is 5. In MAP, 162 students reached the correct answer on this question type with exactly this rule.

## What it does

1. **Answer, rate, explain.** The student picks an option, says how sure they are (guessed / unsure / fairly sure / certain), and writes one sentence.
2. **Reason check.** A small classifier running on the device labels the reason as *sound*, *not enough to tell*, or a *named faulty rule* (22 rules across 8 question types), and combines it with correctness and confidence: secure understanding, lucky answer, confident misconception, and so on.
3. **Break the rule, then re-explain.** For a faulty rule the student gets a counterexample built so that the rule gives a wrong answer, then a short explanation of the idea that always works. The student then explains the original question again in their own words, and the same classifier checks whether the new reasoning is sound ("faulty rule replaced"), followed by a transfer question.
4. **Class view.** Teachers see accuracy next to understanding (right answer *and* sound reason), the most common faulty rules per question, students who were confidently wrong, and a one-week re-check plan. They can paste a CSV of answers and reasons from any form; it is analysed locally.

When the model is unsure it does not label the student; it asks them to explain one step instead.

## How it works

```mermaid
flowchart LR
  S[Answer + confidence + reason] --> R{Keyword rule names a faulty rule?}
  R -- yes --> V[Verdict]
  R -- no --> M[MiniLM-L6 embedding + TF-IDF<br/>logistic head, in a Web Worker]
  M -- p ≥ 0.5 --> V
  M -- p < 0.5 --> Q[Ask: explain one step]
  V --> P[Counterexample + explanation + check]
  V --> T[(Local attempt log)] --> C[Class view]
```

- **Model:** `Xenova/all-MiniLM-L6-v2` (8-bit, 23 MB) via transformers.js for sentence embeddings, plus word and character TF-IDF features, a question one-hot and a correctness flag, feeding a multinomial logistic regression (27 labels, int8 weights, 0.4 MB). The browser implementation reproduces the Python model to four decimal places (`app/src/ml/classifier.test.ts`).
- **Training data:** 26,021 synthetic explanations generated from our own descriptions of each faulty rule (`data/synthetic/`). No real student text was used for training.
- **Content:** 8 items (`app/src/content/items.json`), 22 counterexample sets (`probes.json`), keyword rules (`rules.json`). Every counterexample was checked so that the faulty rule produces one of its options and that option is wrong.

## Evaluation

The shipped classifier was trained only on synthetic text and tested on all **19,464 real explanations** in MAP for the eight question types the app uses. Full numbers: `eval/results/evaluation.json`.

| Model (tested on real MAP explanations, 8 question types) | Category accuracy | Macro-F1 | MAP@3 | "Right answer, flawed reason" precision / recall |
|---|---|---|---|---|
| **RightReason (synthetic-trained, int8 weights as shipped)** | **73.2%** | **0.550** | **0.808** | **73.2% / 55.6%** |
| Most common label | 54.4% | 0.300 | 0.406 | 48.0% / 42.6% |
| Keyword rules only | 45.8% | 0.327 | 0.458 | 36.6% / 96.3% |
| Word/character features only | 72.1% | 0.536 | 0.803 | 69.1% / 56.3% |
| Sentence embedding only | 71.8% | 0.541 | 0.798 | 69.7% / 58.1% |
| Shipped features, first synthetic round only (ablation) | 72.6% | 0.481 | 0.803 | 83.1% / 37.1% |
| Upper bound: same features trained on real MAP data (8 question types; 5-fold, near-duplicates grouped) | 84.8% | 0.740 | 0.918 | 81.2% / 73.1% |

- **Guarded verdicts.** With the app's decision rule (number-free keyword phrasing of a faulty rule first, model at ≥ 0.5, "lucky answer" from the model only at ≥ 0.8 probability), 94.7% of explanations get a verdict immediately, 75.4% of those correct at category level. Of the 180 "right answer, shaky reason" verdicts, 95 (53%) were coded by experts as a misconception, 57 (32%) as an explanation that did not justify the answer, and 28 (16%) as sound reasoning; the 63 decided by keyword phrasings were 67% misconceptions.
- **Class-level estimate.** For random classes of 30 real students, the predicted understanding rate was on average 6.5 percentage points from the true rate.
- **Unseen questions.** Trained on 14 questions and tested on the 15th (category level only), accuracy drops to 55.4% (macro-F1 0.356): each new question type needs its own rule descriptions and synthetic data.
- **Speed (measured on the deployed site, desktop Chrome, fast connection).** Model ready 4.4 s after a cold first visit (about 50 MB of model and runtime files, cached afterwards; 0.2 s on later visits). A verdict takes about 0.14 s. Keyword rules answer instantly while the model loads.

### Limitations

- MAP covers UK students and 15 questions; generalisation beyond them is untested.
- MAP has no confidence ratings, so the confidence-based parts of the design rest on the literature (e.g. hypercorrection) and are untested here.
- About a quarter of MAP explanations are synthetic paraphrases (per its authors) and are not marked; the upper-bound experiment groups near-duplicates to limit leakage. The shipped model never saw MAP text.
- The browser embedding runtime (onnxruntime-web) and the Node runtime used for training differ slightly at the third decimal place.
- The thresholds (0.5, 0.8) and the second-round generation instructions were chosen after inspecting results on the same MAP data, so the reported numbers are somewhat optimistic; an unbiased estimate needs a fresh set of real explanations.
- Number-specific keyword patterns (used only when the model is unsure or still loading) are written for the app's numbers and are not exercised by the MAP evaluation.

## Run it yourself

```bash
# web app
cd app && bun install && bun run test && bun run dev

# evaluation (needs the MAP training file: https://www.kaggle.com/competitions/map-charting-student-math-misunderstandings/data)
cd eval && uv sync && (cd embed && bun install)
mkdir -p .data/map && cp /path/to/train.csv .data/map/
uv run python prepare_embeddings.py   # same MiniLM model as the app, via transformers.js
uv run python map_stats.py           # problem statistics quoted above
uv run python evaluate.py            # E1–E6, writes results/evaluation.json
```

`eval/gen_synthetic.py` regenerates the synthetic data; `eval/train_app_head.py` retrains and exports the browser model.

## Open source and data

| Component | Licence | Use |
|---|---|---|
| [transformers.js](https://github.com/huggingface/transformers.js) 4.3 | Apache-2.0 | in-browser inference |
| [Xenova/all-MiniLM-L6-v2](https://huggingface.co/Xenova/all-MiniLM-L6-v2) (from sentence-transformers/all-MiniLM-L6-v2) | Apache-2.0 | sentence embeddings |
| [onnxruntime-web](https://github.com/microsoft/onnxruntime) | MIT | WASM runtime |
| [React](https://react.dev), [Vite](https://vite.dev), [KaTeX](https://katex.org) | MIT | UI, build, maths rendering |
| [scikit-learn](https://scikit-learn.org), pandas, NumPy, SciPy | BSD-3-Clause | training and evaluation |
| [MAP – Charting Student Math Misunderstandings](https://www.kaggle.com/competitions/map-charting-student-math-misunderstandings) (Eedi, Vanderbilt University, The Learning Agency) | CC BY-NC 4.0 per competition rules | **evaluation only**; no rows, text or MAP-trained weights are included in this repository |

## AI use

AI coding assistants were used to write code and documentation. A large language model generated the synthetic training explanations (`data/synthetic/`, model recorded per row) and helped draft counterexample items, all of which were checked by script and by hand. The app itself calls no AI service at run time.

## Licence

MIT (code, content and synthetic data).
