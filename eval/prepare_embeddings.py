"""Compute sentence embeddings for MAP and the synthetic set with the same transformers.js model the app uses.

Writes .data/emb/{map,synth}_minilm.{f32,json}. Requires `bun install` in eval/embed.
"""
from __future__ import annotations

import argparse
import subprocess
from pathlib import Path

import pandas as pd

from features import ROOT

HERE = Path(__file__).resolve().parent


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--map", default=".data/map/train.csv")
    ap.add_argument("--synth", default=str(ROOT / "data" / "synthetic" / "explanations.jsonl"))
    args = ap.parse_args()
    emb = HERE / ".data" / "emb"
    emb.mkdir(parents=True, exist_ok=True)
    mp = pd.read_csv(args.map)
    mp.rename(columns={"row_id": "id", "StudentExplanation": "text"})[["id", "text"]].assign(
        text=lambda d: d["text"].fillna("").astype(str)).to_json(emb / "map_expl.jsonl", orient="records", lines=True)
    pd.read_json(args.synth, lines=True)[["id", "text"]].to_json(emb / "synth_expl.jsonl", orient="records", lines=True)
    for name in ("map", "synth"):
        subprocess.run(["bun", "embed.ts", str(emb / f"{name}_expl.jsonl"), str(emb / f"{name}_minilm")],
                       cwd=HERE / "embed", check=True)


if __name__ == "__main__":
    main()
