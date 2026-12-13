# Synthetic student explanations

`explanations.jsonl` is the only training data for the classifier shipped in the RightReason web app.

## How it was made

- Generator: `eval/gen_synthetic.py`, calling a large language model through the Codex CLI (`codex exec`, read-only sandbox). The model name is stored in each row (`model`).
- Inputs to the generator: the question text and options from `app/src/content/items.json`, our own one-paragraph description of the correct reasoning, and our own description of each faulty rule. **No real student text was given to the generator.**
- Each item is generated twice: with the app's numbers (`version: "app"`) and with the numbers of the matching public MAP question (`version: "eval"`), so the classifier can be tested on real MAP explanations without ever training on them.
- Round 1 (`round: 1`): four writing styles, short label descriptions. Round 2 (`round: 2`): six writing styles, plus realistic boundary cases for "no clear reasoning" (partial methods, restated facts, muddled working) and the rare "wrong option, sound method" label.
- Exact duplicates (case- and whitespace-insensitive) are removed.

## Fields

| field | meaning |
|---|---|
| `id` | stable hash of item, version, label and text |
| `item`, `template` | app item id and the MAP question id it mirrors |
| `version` | `app` numbers or `eval` (MAP-structure) numbers |
| `label` | `<True\|False>_<Correct\|Neither\|Misconception>:<misconception key or NA>` (MAP taxonomy); `True` means the chosen option is correct |
| `chosen` | option(s) the imagined student picked |
| `style` | writing-style instruction used |
| `text` | the explanation |
| `model`, `round` | generator model and generation round |

## Licence

Released under the same MIT licence as the code. The texts are fictional and contain no personal data.
