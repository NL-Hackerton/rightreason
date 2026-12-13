"""Train the classifier shipped in the web app (synthetic explanations only) and export it.

Writes app/public/model/classifier.json (vocabularies, idf, classes, scales, intercepts, allowed classes
per template) and app/public/model/classifier.bin (int8 coefficients, row-major [classes x features]).
Also writes app/src/ml/__fixtures__/golden.json: probabilities for a few texts so the TypeScript
implementation can be checked against scikit-learn.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
from sklearn.linear_model import LogisticRegression

from features import ROOT, Featurizer, allowed_mask, app_templates, class_templates_of, load_synthetic, masked_proba


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--synth", default=str(ROOT / "data" / "synthetic" / "explanations.jsonl"))
    ap.add_argument("--synth-emb", default=".data/emb/synth_minilm")
    ap.add_argument("--C", type=float, default=4.0)
    ap.add_argument("--out-dir", default=str(ROOT / "app" / "public" / "model"))
    ap.add_argument("--golden", default=str(ROOT / "app" / "src" / "ml" / "__fixtures__" / "golden.json"))
    args = ap.parse_args()

    syn = load_synthetic(args.synth, args.synth_emb)
    temps = app_templates()
    feat = Featurizer(temps)
    X = feat.fit_transform(syn)
    clf = LogisticRegression(max_iter=4000, C=args.C, random_state=0).fit(X, syn["label"].values)
    ctemps = class_templates_of(syn)

    coef = clf.coef_.astype(np.float32)
    scale = np.abs(coef).max(axis=1, keepdims=True) / 127.0
    q = np.clip(np.round(coef / scale), -127, 127).astype(np.int8)
    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    (out / "classifier.bin").write_bytes(q.tobytes())
    payload = {
        "format": 1,
        "feature_order": ["word_tfidf", "char_tfidf", "embedding", "template_onehot", "is_correct"],
        "embedding": {"model": "Xenova/all-MiniLM-L6-v2", "dtype": "q8", "pooling": "mean", "normalize": True, "dim": 384},
        "word": {"vocab": {k: int(v) for k, v in feat.word.vocabulary_.items()}, "idf": np.round(feat.word.idf_, 6).tolist(),
                 "ngram": [1, 2], "token_pattern": "\\b\\w+\\b", "sublinear_tf": True, "norm": "l2"},
        "char": {"vocab": {k: int(v) for k, v in feat.char.vocabulary_.items()}, "idf": np.round(feat.char.idf_, 6).tolist(),
                 "ngram": [3, 4], "analyzer": "char_wb", "sublinear_tf": True, "norm": "l2"},
        "templates": temps,
        "classes": clf.classes_.tolist(),
        "class_templates": {c: sorted(int(t) for t in ts) for c, ts in ctemps.items()},
        "scale": np.round(scale[:, 0], 9).tolist(),
        "intercept": np.round(clf.intercept_, 6).tolist(),
        "n_features": int(q.shape[1]),
        "training_data": "RightReason synthetic explanations (data/synthetic/explanations.jsonl)",
    }
    (out / "classifier.json").write_text(json.dumps(payload, separators=(",", ":")))
    print(f"classes {len(clf.classes_)}, features {q.shape[1]}, bin {q.nbytes/1e6:.2f} MB, json {(out / 'classifier.json').stat().st_size/1e6:.2f} MB")

    # Golden fixtures: quantised-weight probabilities for a handful of synthetic rows.
    sample = syn.groupby("label").head(1).head(12).copy()
    sample.attrs["emb"] = syn.attrs["emb"][sample.index.values]
    Xs = feat.transform(sample).toarray()
    logits = Xs @ (q.astype(np.float32) * scale).T + clf.intercept_
    proba = np.exp(logits - logits.max(1, keepdims=True))
    proba /= proba.sum(1, keepdims=True)
    mask = allowed_mask(clf.classes_, sample["template"].values, sample["is_correct"].values, ctemps)
    proba = masked_proba(proba, mask)
    golden = [{"text": t, "template": int(tp), "is_correct": int(ic), "embedding": e.round(6).tolist(),
               "top": clf.classes_[p.argmax()], "proba": p.round(6).tolist()}
              for t, tp, ic, e, p in zip(sample["text"], sample["template"], sample["is_correct"], sample.attrs["emb"], proba)]
    Path(args.golden).parent.mkdir(parents=True, exist_ok=True)
    Path(args.golden).write_text(json.dumps(golden))
    print(f"golden fixtures: {len(golden)}")


if __name__ == "__main__":
    main()
