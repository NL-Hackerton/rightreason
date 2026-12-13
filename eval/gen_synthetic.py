"""Generate synthetic student explanations for the RightReason classifier.

The generator only sees the item text, the answer options, and our own descriptions of the
correct reasoning and of each misconception (product/app/src/content/items.json). No MAP student
text is ever given to the model, so the output is an independent, redistributable training set.

Backend: the Codex CLI (`codex exec`, read-only sandbox). One call covers one item view
(app numbers or MAP-structure numbers), one writing style and every label of that item.

Output: product/data/synthetic/explanations.jsonl, one JSON object per explanation:
  {id, item, template, version, label, chosen, style, text, model}
where label uses the MAP taxonomy "<True|False>_<Correct|Neither|Misconception>:<key|NA>".
"""
from __future__ import annotations

import argparse
import hashlib
import json
import re
import subprocess
import sys
import tempfile
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
ITEMS = ROOT / "app" / "src" / "content" / "items.json"
OUT = ROOT / "data" / "synthetic" / "explanations.jsonl"

STYLES = {
    "casual": "Very short and casual, 4-15 words, mostly lower case, typical spelling mistakes and missing punctuation, like a quick reply typed on a school tablet.",
    "stepwise": "One or two sentences that walk through the numbers step by step, 15-35 words, ordinary pupil wording, a few spelling or grammar slips.",
    "because": "Starts with phrases like 'I think this because', 'because', 'its this one because' or 'I chose it because', 8-25 words, mixed spelling quality.",
    "mixed": "A realistic mix of lengths (3-40 words) and writing abilities, from weak writers to articulate ones; vary vocabulary and sentence shape a lot.",
    # round 2 additions
    "numeric": "Mostly bare working with very few words, e.g. numbers, operations and an equals sign, sometimes with one short word like 'so' or 'then'; 3-20 tokens.",
    "uk": "UK secondary-school pupil phrasing ('times', 'take away', 'cos', 'lots of', 'top number', 'bottom number', 'goes into'), 6-30 words, some misspellings.",
}
ROUND_STYLES = {1: ["casual", "stepwise", "because", "mixed"], 2: list(STYLES)}

PREAMBLE = (
    "You write realistic short written explanations that 11-14 year old students type after answering a "
    "multiple-choice maths question. Imitate real pupils, including their mistakes and informal language. "
    "Never mention misconceptions, labels, rules, or say that the reasoning is wrong. Do not run any tools or "
    "commands; answer directly.\n\n"
)


def strip_tex(s: str) -> str:
    s = s.replace("\\(", "").replace("\\)", "")
    s = re.sub(r"\\frac\{([^}]*)\}\{([^}]*)\}", r"\1/\2", s)
    s = re.sub(r"\\text\{([^}]*)\}", r"\1", s)
    return s.replace("\\times", "x").replace("\\", "")


def item_views(item: dict) -> list[dict]:
    """The app-number view and the MAP-structure (eval) view of an item."""
    return [
        {"version": "app", "stem": strip_tex(item["stem"]), "choices": [strip_tex(c["tex"]) for c in item["choices"]]},
        {"version": "eval", "stem": strip_tex(item["evalStem"]),
         "choices": [re.sub(r"\s*\(correct\)", "", c) for c in item["evalChoices"]]},
    ]


def label_briefs(item: dict, view: dict, rnd: int) -> list[dict]:
    """One brief per label the classifier must learn for this item view.

    Round 1 used short briefs. Round 2 adds the boundary cases real pupils write (partial methods,
    restated facts, muddled working) for the Neither labels, and the rare 'wrong answer, sound method'
    (False_Correct) label."""
    ci = next(i for i, c in enumerate(item["choices"]) if c.get("correct"))
    correct = view["choices"][ci]
    wrong = [view["choices"][i] for i, c in enumerate(item["choices"]) if not c.get("correct")]
    if rnd == 1:
        true_neither = ("restates the answer, says they guessed or just know, a vague phrase, or a method too sketchy to judge.")
        false_neither = ("restates the answer, guessing, vague phrases, or an unclear method that is not a systematic error.")
    else:
        known = " | ".join(m["description"] for m in item["misconceptions"].values())
        true_neither = ("mix these kinds: only restates the answer or a fact about it (e.g. 'it is the biggest'); describes "
                        "the first step of a method but never reaches or justifies the answer; mentions an operation or "
                        "keyword without saying what was done; a reason that is true but does not explain why this answer is right; "
                        "'I guessed' or 'I just know'; or confused working that happens to end at the right answer without a clear method. "
                        "None of them should give a complete correct justification.")
        false_neither = ("mix these kinds: restates the chosen answer; muddled or garbled working with arbitrary numbers; "
                         "a misread question; a half-started method; guessing; a vague feeling. The reasoning must NOT match "
                         f"any of these systematic errors: {known}")
    out = [
        {"label": "True_Correct:NA", "chosen": correct,
         "brief": f"Chose {correct} (correct) and explains correct reasoning, using varied wording and methods. Correct reasoning: {item['correctReasoning']}"},
        {"label": "True_Neither:NA", "chosen": correct,
         "brief": f"Chose {correct} (correct) but the explanation shows no real reasoning: {true_neither}"},
        {"label": "False_Neither:NA", "chosen": " / ".join(wrong),
         "brief": f"Chose one of the wrong answers ({', '.join(wrong)}; vary which) and the explanation shows no real reasoning: {false_neither}"},
    ]
    if rnd >= 2:
        out.append({"label": "False_Correct:NA", "chosen": " / ".join(wrong),
                    "brief": f"Chose one of the wrong answers ({', '.join(wrong)}; vary which) by a slip or mis-click, but the explanation "
                             f"describes the correct method and often the correct result: {item['correctReasoning']}"})
    for key, mis in item["misconceptions"].items():
        picks = [view["choices"][i] for i, c in enumerate(item["choices"]) if c.get("misconception") == key]
        if picks:
            out.append({"label": f"False_Misconception:{key}", "chosen": " / ".join(picks),
                        "brief": f"Chose {' or '.join(picks)}; the explanation shows this way of thinking, in the pupil's own words with the actual numbers: {mis['description']}"})
        if mis.get("canGiveCorrect"):
            out.append({"label": f"True_Misconception:{key}", "chosen": correct,
                        "brief": f"Chose {correct}, the correct answer, but only by luck; the explanation shows this faulty way of thinking, in the pupil's own words with the actual numbers: {mis['description']}"})
    return out


def build_prompt(view: dict, briefs: list[dict], style: str, n: int) -> str:
    lines = [PREAMBLE, f"Question: {view['stem']}", f"Options: {', '.join(view['choices'])}", "",
             f"Writing style for every explanation: {STYLES[style]}", "",
             f"For each situation below write {n} different explanations, each by a different pupil."]
    for k, b in enumerate(briefs, 1):
        lines.append(f"S{k}: {b['brief']}")
    keys = ", ".join(f'"S{k}": [...]' for k in range(1, len(briefs) + 1))
    lines += ["", f"Return only one JSON object of the form {{{keys}}} where each value is an array of {n} strings. No other text."]
    return "\n".join(lines)


def run_codex(prompt: str, model: str, effort: str, timeout: int = 600) -> str:
    with tempfile.TemporaryDirectory() as tmp:
        last = Path(tmp) / "last.txt"
        cmd = ["codex", "exec", "--skip-git-repo-check", "--sandbox", "read-only", "-m", model,
               "-c", f"model_reasoning_effort={effort}", "-o", str(last), "-"]
        subprocess.run(cmd, input=prompt, text=True, capture_output=True, cwd=tmp, timeout=timeout, check=False)
        return last.read_text() if last.exists() else ""


def parse_object(text: str) -> dict:
    m = re.search(r"\{.*\}", text, re.S)
    if not m:
        return {}
    try:
        obj = json.loads(m.group(0))
    except json.JSONDecodeError:
        return {}
    return obj if isinstance(obj, dict) else {}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=25, help="explanations per label per call")
    ap.add_argument("--model", default="gpt-6.1-terra")
    ap.add_argument("--effort", default="low")
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--limit", type=int, default=0, help="only run the first N calls (smoke test)")
    ap.add_argument("--round", type=int, default=2, choices=[1, 2], help="brief/style set; rows are merged into --out")
    ap.add_argument("--out", default=str(OUT))
    args = ap.parse_args()

    items = json.loads(ITEMS.read_text())["items"]
    jobs = []
    for item in items:
        for view in item_views(item):
            briefs = label_briefs(item, view, args.round)
            for style in ROUND_STYLES[args.round]:
                jobs.append((item, view, briefs, style))
    if args.limit:
        jobs = jobs[: args.limit]
    model_tag = f"{args.model} via codex exec"
    print(f"round {args.round}: {len(jobs)} calls, model {model_tag}", file=sys.stderr)

    def work(job):
        item, view, briefs, style = job
        for _ in range(3):
            obj = parse_object(run_codex(build_prompt(view, briefs, style, args.n), args.model, args.effort))
            if obj:
                return job, obj
        return job, {}

    out_path = Path(args.out)
    rows: list[dict] = []
    if out_path.exists():
        rows = [{"round": 1, **json.loads(line)} for line in out_path.read_text().splitlines() if line.strip()]
    seen: set[str] = {re.sub(r"\s+", " ", r["text"].lower()) for r in rows}
    before = len(rows)
    failed = 0
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        futures = [pool.submit(work, j) for j in jobs]
        for k, fut in enumerate(as_completed(futures), 1):
            (item, view, briefs, style), obj = fut.result()
            if not obj:
                failed += 1
            for idx, b in enumerate(briefs, 1):
                for text in obj.get(f"S{idx}", []):
                    if not isinstance(text, str) or not text.strip():
                        continue
                    norm = re.sub(r"\s+", " ", text.strip().lower())
                    if norm in seen:
                        continue
                    seen.add(norm)
                    rid = hashlib.sha1(f"{item['id']}|{view['version']}|{b['label']}|{norm}".encode()).hexdigest()[:12]
                    rows.append({"id": rid, "item": item["id"], "template": item["template"], "version": view["version"],
                                 "label": b["label"], "chosen": b["chosen"], "style": style, "text": text.strip(),
                                 "model": model_tag, "round": args.round})
            print(f"{k}/{len(jobs)} calls, {len(rows) - before} new rows, {failed} failed", file=sys.stderr, flush=True)

    rows.sort(key=lambda r: (r["round"], r["item"], r["version"], r["label"], r["style"], r["id"]))
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    print(f"wrote {len(rows)} rows to {out_path} ({failed} failed calls)", file=sys.stderr)


if __name__ == "__main__":
    main()
