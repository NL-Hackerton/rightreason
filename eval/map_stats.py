"""Aggregate statistics from MAP quoted in the write-up (no rows or text are written)."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import pandas as pd

from features import app_templates


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--map", default=".data/map/train.csv")
    ap.add_argument("--out", default="results/map_stats.json")
    args = ap.parse_args()
    df = pd.read_csv(args.map)
    df["Misconception"] = df["Misconception"].fillna("NA")
    correct = df[df["Category"].str.startswith("True")]
    wrong = df[df["Category"].str.startswith("False")]
    cat = df["Category"].value_counts().to_dict()
    tacking = df[(df["QuestionId"] == 89443) & (df["Category"] == "True_Misconception") & (df["Misconception"] == "Tacking")]
    out = {
        "source": "MAP - Charting Student Math Misunderstandings, train.csv",
        "rows": int(len(df)), "questions": int(df["QuestionId"].nunique()),
        "category_counts": {k: int(v) for k, v in cat.items()},
        "correct_answer_rows": int(len(correct)),
        "correct_answer_with_correct_reasoning_share": round(float((correct["Category"] == "True_Correct").mean()), 4),
        "correct_answer_without_correct_reasoning_share": round(float((correct["Category"] != "True_Correct").mean()), 4),
        "wrong_answer_rows": int(len(wrong)),
        "wrong_answer_named_misconception_share": round(float((wrong["Category"] == "False_Misconception").mean()), 4),
        "neg_subtraction_correct_by_tacking": int(len(tacking)),
        "app_template_rows": int(df["QuestionId"].isin(app_templates()).sum()),
        "per_question_correct_vs_understanding": {
            int(q): {"rows": int(len(g)),
                     "accuracy_rate": round(float(g["Category"].str.startswith("True").mean()), 4),
                     "understanding_rate": round(float((g["Category"] == "True_Correct").mean()), 4)}
            for q, g in df.groupby("QuestionId")},
    }
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(out, indent=2))
    print(json.dumps({k: v for k, v in out.items() if k != "per_question_correct_vs_understanding"}, indent=2))


if __name__ == "__main__":
    main()
