"""RightReason evaluation suite (E1-E6 in the project write-up).

E1  App classifier: trained ONLY on synthetic explanations, evaluated on every real MAP explanation
    for the 8 app templates (no MAP text is used for training).
E2  Upper bound: classifier trained on MAP, 5-fold CV with near-duplicate explanations (cosine >= 0.95
    within a question) kept in the same fold. Reported for all 15 questions and for the 8 app templates.
E3  Baselines: majority label per (template, correctness); keyword rules (app fallback);
    TF-IDF-only and embedding-only synthetic-trained variants.
E4  Unseen-question generalisation: leave-one-question-out on MAP, Category level, no template one-hot.
E5  Abstain thresholds for the E1 classifier: coverage and precision/recall of the "correct answer,
    flawed reasoning" flag when low-confidence verdicts are deferred to a follow-up question.
E6  Class-level estimate: random classes of 30 MAP students per template (1,000 draws); mean absolute
    error of the predicted "understanding rate" (share of True_Correct).

Only aggregate numbers are written (results/*.json); no MAP rows or text leave .data/.
"""
from __future__ import annotations

import argparse
import json
import re
import time
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.sparse.csgraph import connected_components
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score, precision_recall_fscore_support
from sklearn.model_selection import GroupKFold
from sklearn.neighbors import radius_neighbors_graph

from features import (Featurizer, allowed_mask, app_templates, class_templates_of, load_map,
                      load_synthetic, masked_proba, use_int8_weights, ROOT)

SEED = 0
FLAWED = ("True_Misconception", "True_Neither")


def fit(feat: Featurizer, train: pd.DataFrame, C: float):
    X = feat.fit_transform(train)
    clf = LogisticRegression(max_iter=4000, C=C, random_state=SEED)
    clf.fit(X, train["label"].values)
    return clf


def predict(feat: Featurizer, clf, test: pd.DataFrame, ctemps: dict) -> np.ndarray:
    proba = clf.predict_proba(feat.transform(test))
    mask = allowed_mask(clf.classes_, test["template"].values, test["is_correct"].values, ctemps)
    return masked_proba(proba, mask)


def map_at_3(y: np.ndarray, proba: np.ndarray, classes: np.ndarray) -> float:
    """MAP@3 over the joint label; ranks with zero probability (e.g. one-hot baselines) never score."""
    top3 = np.argsort(-proba, axis=1)[:, :3]
    idx = {c: i for i, c in enumerate(classes)}
    s = 0.0
    for t, row, pr in zip(y, top3, proba):
        hit = np.where(row == idx.get(t, -1))[0]
        if len(hit) and pr[row[hit[0]]] > 0:
            s += 1.0 / (hit[0] + 1)
    return s / len(y)


def metrics(y: np.ndarray, proba: np.ndarray, classes: np.ndarray) -> dict:
    pred = classes[proba.argmax(1)]
    ct = pd.Series(y).str.split(":").str[0]
    cp = pd.Series(pred).str.split(":").str[0]
    out = {
        "rows": int(len(y)),
        "category_accuracy": accuracy_score(ct, cp),
        "category_macro_f1": f1_score(ct, cp, average="macro"),
        "joint_accuracy": accuracy_score(y, pred),
        "joint_map_at_3": map_at_3(y, proba, classes),
    }
    for name, cats in [("flawed_correct", FLAWED), ("true_misconception", ("True_Misconception",)),
                       ("true_neither", ("True_Neither",)), ("false_misconception", ("False_Misconception",))]:
        p, r, f, _ = precision_recall_fscore_support(ct.isin(cats), cp.isin(cats), average="binary", zero_division=0)
        out[f"{name}_precision"], out[f"{name}_recall"], out[f"{name}_f1"] = p, r, f
        out[f"{name}_support"] = int(ct.isin(cats).sum())
    # exact misconception label accuracy among rows whose true category is a misconception
    mis = ct.str.endswith("Misconception").values
    out["misconception_name_accuracy"] = float((pred[mis] == y[mis]).mean()) if mis.any() else None
    return {k: (round(v, 4) if isinstance(v, float) else v) for k, v in out.items()}


def near_dup_groups(df: pd.DataFrame, thr: float = 0.95) -> np.ndarray:
    groups = np.zeros(len(df), dtype=int)
    offset = 0
    emb = df.attrs["emb"]
    for q, idx in df.groupby("template").indices.items():
        g = radius_neighbors_graph(emb[idx], radius=float(np.sqrt(2 - 2 * thr)), metric="euclidean")
        n, lab = connected_components(g, directed=False)
        groups[idx] = lab + offset
        offset += n
    return groups


def majority_baseline(train: pd.DataFrame, test: pd.DataFrame, classes: np.ndarray) -> np.ndarray:
    top = train.groupby(["template", "is_correct"])["label"].agg(lambda s: s.value_counts().index[0])
    proba = np.zeros((len(test), len(classes)))
    idx = {c: i for i, c in enumerate(classes)}
    for r, (t, c) in enumerate(zip(test["template"], test["is_correct"])):
        lab = top.get((t, c))
        if lab in idx:
            proba[r, idx[lab]] = 1.0
    return proba


def _norm_answer(s: str) -> str:
    s = re.sub(r"\s*\(correct\)", "", str(s))
    s = s.replace("\\(", "").replace("\\)", "")
    s = re.sub(r"\\frac\{([^}]*)\}\{([^}]*)\}", r"\1/\2", s)
    return re.sub(r"\s+", "", s).lower()


def rules_baseline(test: pd.DataFrame, classes: np.ndarray, number_free: bool = False) -> np.ndarray:
    """Keyword rules from app/src/content/rules.json, applied exactly as app/src/ml/rules.ts applyRules().
    Unmatched rows get the Neither label. With number_free, patterns that mention digits are ignored and
    rules whose required (`all`) patterns mention digits are skipped. MAP answers are mapped to option
    keys through each item's evalChoices."""
    rules = json.loads((ROOT / "app" / "src" / "content" / "rules.json").read_text())["rules"]
    items = json.loads((ROOT / "app" / "src" / "content" / "items.json").read_text())["items"]
    by_t = {it["template"]: it for it in items}
    keymap = {it["template"]: {_norm_answer(v): it["choices"][i]["key"] for i, v in enumerate(it["evalChoices"])} for it in items}
    idx = {c: i for i, c in enumerate(classes)}
    proba = np.zeros((len(test), len(classes)))
    has_digit = re.compile(r"\d")
    for r, (t, c, text, ans) in enumerate(zip(test["template"], test["is_correct"], test["text"].str.lower(), test["MC_Answer"])):
        key = keymap.get(t, {}).get(_norm_answer(ans))
        label = "Neither"
        for rule in rules.get(by_t[t]["id"], []) if t in by_t else []:
            if rule.get("answer") and key not in rule["answer"]:
                continue
            allp = rule.get("all", [])
            if number_free and any(has_digit.search(p) for p in allp):
                continue
            anyp = [p for p in rule.get("any", []) if not (number_free and has_digit.search(p))]
            if not anyp and not allp:
                continue
            if anyp and not any(re.search(p, text, re.I) for p in anyp):
                continue
            if allp and not all(re.search(p, text, re.I) for p in allp):
                continue
            label = rule["label"]
            break
        prefix = "True" if c == 1 else "False"
        full = f"{prefix}_{label}:NA" if label in ("Correct", "Neither") else f"{prefix}_Misconception:{label}"
        if full in idx:
            proba[r, idx[full]] = 1.0
        elif f"{prefix}_Neither:NA" in idx:
            proba[r, idx[f"{prefix}_Neither:NA"]] = 1.0
    return proba


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--map", default=".data/map/train.csv")
    ap.add_argument("--map-emb", default=".data/emb/map_minilm")
    ap.add_argument("--synth", default=str(ROOT / "data" / "synthetic" / "explanations.jsonl"))
    ap.add_argument("--synth-emb", default=".data/emb/synth_minilm")
    ap.add_argument("--C", type=float, default=4.0)
    ap.add_argument("--only", default="", help="comma list of experiments to run, e.g. E1,E5")
    ap.add_argument("--out", default="results/evaluation.json")
    args = ap.parse_args()
    run = set(args.only.split(",")) if args.only else {"E1", "E2", "E3", "E4", "E5", "E6"}

    t0 = time.time()
    mp = load_map(args.map, args.map_emb)
    apps = app_templates()
    mp8 = mp[mp["template"].isin(apps)].copy()
    mp8.attrs["emb"] = mp.attrs["emb"][mp["template"].isin(apps).values]
    res: dict = {"protocol": {"seed": SEED, "C": args.C, "map_rows": int(len(mp)), "map_rows_app_templates": int(len(mp8)),
                              "app_templates": apps, "embedding": "Xenova/all-MiniLM-L6-v2 q8 (transformers.js)"}}
    out_path = Path(args.out)
    if out_path.exists() and args.only:
        old = json.loads(out_path.read_text())
        res = {**old, "protocol": {**old.get("protocol", {}), **res["protocol"]}}

    syn = load_synthetic(args.synth, args.synth_emb) if {"E1", "E3", "E5", "E6"} & run else None
    if syn is not None:
        res["protocol"]["synthetic_rows"] = int(len(syn))
        ctemps = class_templates_of(syn)
        feat = Featurizer(apps)
        clf = fit(feat, syn, args.C)
        use_int8_weights(clf)  # evaluate exactly the int8 weights shipped to the browser
        proba = predict(feat, clf, mp8, ctemps)
        y = mp8["label"].values
        res["protocol"]["shipped_weights"] = "int8 per-class symmetric quantisation (as exported by train_app_head.py)"

        # Shipped decision logic, mirroring app/src/ml/engine.ts diagnose():
        #  1. right answer + a number-free keyword phrasing of a faulty rule -> that rule;
        #  2. model label; a model-only faulty-rule verdict on a right answer needs >= 0.8 probability mass on
        #     faulty-rule labels, otherwise it is downgraded to "no clear reasoning";
        #  3. if the model's top probability < 0.5: any keyword rule (Correct or a faulty rule) if one matches,
        #     otherwise the student is asked to explain more (not covered; after a skip the model's label is used).
        rp_nf = rules_baseline(mp8, clf.classes_, number_free=True)
        rp = rules_baseline(mp8, clf.classes_)
        nf_lab = clf.classes_[rp_nf.argmax(1)]
        rule_lab = clf.classes_[rp.argmax(1)]
        nf_mis = pd.Series(nf_lab).str.contains("Misconception").values
        rule_mis = pd.Series(rule_lab).str.contains("Misconception").values
        rule_ok = pd.Series(rule_lab).str.endswith("Correct:NA").values
        conf = proba.max(1)
        model_lab = clf.classes_[proba.argmax(1)].astype(object)
        tm_cols = [j for j, c in enumerate(clf.classes_) if c.startswith("True_Misconception")]
        tm_mass = proba[:, tm_cols].sum(1)
        is_true = mp8["is_correct"].values == 1
        downgrade = is_true & pd.Series(model_lab).str.startswith("True_Misconception").values & (tm_mass < 0.8)
        model_lab[downgrade] = "True_Neither:NA"
        final = model_lab.copy()
        covered = np.ones(len(final), dtype=bool)
        first = is_true & nf_mis
        final[first] = nf_lab[first]
        low = ~first & (conf < 0.5)
        fallback = low & (rule_ok | rule_mis)
        final[fallback] = rule_lab[fallback]
        covered[low & ~fallback] = False
        onehot = (final[:, None] == clf.classes_[None, :]).astype(float)

        if "E1" in run:
            e1 = {"split": "train: synthetic only; test: all MAP rows of the 8 app templates; int8 weights", **metrics(y, proba, clf.classes_)}
            e1["per_template"] = {int(t): metrics(y[idx], proba[idx], clf.classes_)
                                  for t, idx in mp8.groupby("template").indices.items()}
            res["E1"] = e1
            print("E1", {k: v for k, v in e1.items() if k != "per_template"}, flush=True)
            lucky_flag = pd.Series(final).str.startswith("True_Misconception").values
            true_cat = pd.Series(y).str.split(":").str[0].values
            res["E1_shipped"] = {
                "rule": "number-free keyword rule first for right answers; model with >=0.8 mass needed for 'right answer, faulty rule'; below 0.5 a keyword rule or a follow-up question",
                "coverage_without_follow_up": round(float(covered.mean()), 4),
                "decided_by_rules_share": round(float((first | fallback).mean()), 4),
                "lucky_by_rules": int((first).sum()),
                "lucky_by_rules_true_misconception_share": round(float((true_cat[first] == "True_Misconception").mean()), 4) if first.any() else None,
                "covered": metrics(y[covered], onehot[covered], clf.classes_),
                "after_skip": metrics(y, onehot, clf.classes_),
                "lucky_verdicts": int(lucky_flag.sum()),
                "lucky_verdicts_true_label_share": {k: round(float(v), 4) for k, v in
                                                    pd.Series(true_cat[lucky_flag]).value_counts(normalize=True).items()},
            }
            print("E1_shipped", {k: v for k, v in res["E1_shipped"].items() if k not in ("covered", "after_skip")},
                  res["E1_shipped"]["covered"]["category_accuracy"], flush=True)
        if "E3" in run:
            e3 = {"majority_from_synthetic": metrics(y, majority_baseline(syn, mp8, clf.classes_), clf.classes_)}
            if (ROOT / "app" / "src" / "content" / "rules.json").exists():
                e3["keyword_rules"] = metrics(y, rules_baseline(mp8, clf.classes_), clf.classes_)
            for name, kw in [("tfidf_only_synthetic", {"use_embedding": False}), ("embedding_only_synthetic", {"use_tfidf": False})]:
                f2 = Featurizer(apps, **kw)
                c2 = fit(f2, syn, args.C)
                e3[name] = metrics(y, predict(f2, c2, mp8, ctemps), c2.classes_)
            # Ablation: first synthetic round only (short label descriptions, four styles).
            r1 = (syn["round"] == 1).values
            syn1 = syn[r1].copy()
            syn1.attrs["emb"] = syn.attrs["emb"][r1]
            f1 = Featurizer(apps)
            c1 = fit(f1, syn1, args.C)
            e3["synthetic_round1_only"] = metrics(y, predict(f1, c1, mp8, class_templates_of(syn1)), c1.classes_)
            res["E3"] = e3
            print("E3", {k: (v["category_accuracy"], v["category_macro_f1"]) for k, v in e3.items()}, flush=True)
        if "E5" in run:
            conf = proba.max(1)
            pred = clf.classes_[proba.argmax(1)]
            ct = pd.Series(y).str.split(":").str[0].values
            cp = pd.Series(pred).str.split(":").str[0].values
            rows = []
            for th in [0.0, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9]:
                keep = conf >= th
                flag_t = np.isin(ct, FLAWED)
                flag_p = np.isin(cp, FLAWED) & keep
                tp = int((flag_t & flag_p).sum())
                tm_p = (cp == "True_Misconception") & keep
                tm_tp = int(((ct == "True_Misconception") & tm_p).sum())
                rows.append({"threshold": th, "coverage": round(float(keep.mean()), 4),
                             "category_accuracy_on_covered": round(float((ct[keep] == cp[keep]).mean()), 4) if keep.any() else None,
                             "flawed_flags": int(flag_p.sum()), "flawed_precision": round(tp / max(int(flag_p.sum()), 1), 4),
                             "flawed_recall": round(tp / max(int(flag_t.sum()), 1), 4),
                             "true_misconception_flags": int(tm_p.sum()),
                             "true_misconception_precision": round(tm_tp / max(int(tm_p.sum()), 1), 4),
                             "true_misconception_recall": round(tm_tp / max(int((ct == 'True_Misconception').sum()), 1), 4)})
            res["E5"] = rows
            print("E5", rows, flush=True)
        if "E6" in run:
            # Class-level estimate as shown in the class view: shipped decision labels (after a skip the model's
            # label is used); the model-only argmax estimate is reported alongside.
            rng = np.random.default_rng(SEED)
            model_pred = clf.classes_[proba.argmax(1)]
            e6 = {}
            errs_all, errs_model_all = [], []
            for t, idx in mp8.groupby("template").indices.items():
                true_u = (y[idx] == "True_Correct:NA").astype(float)
                pred_u = (final[idx] == "True_Correct:NA").astype(float)
                model_u = (model_pred[idx] == "True_Correct:NA").astype(float)
                acc = mp8["is_correct"].values[idx].astype(float)
                errs, errs_m, gaps = [], [], []
                for _ in range(1000):
                    s = rng.choice(len(idx), size=30, replace=False)
                    errs.append(abs(pred_u[s].mean() - true_u[s].mean()))
                    errs_m.append(abs(model_u[s].mean() - true_u[s].mean()))
                    gaps.append(acc[s].mean() - true_u[s].mean())
                errs_all += errs
                errs_model_all += errs_m
                e6[int(t)] = {"mae_understanding_rate": round(float(np.mean(errs)), 4),
                              "p90_abs_error": round(float(np.percentile(errs, 90)), 4),
                              "mean_accuracy_rate": round(float(acc.mean()), 4),
                              "mean_true_understanding_rate": round(float(true_u.mean()), 4),
                              "mean_gap_accuracy_minus_understanding": round(float(np.mean(gaps)), 4)}
            res["E6"] = {"class_size": 30, "draws_per_template": 1000, "labels": "shipped decision logic",
                         "overall_mae": round(float(np.mean(errs_all)), 4),
                         "overall_mae_model_only": round(float(np.mean(errs_model_all)), 4), "per_template": e6}
            print("E6", res["E6"]["overall_mae"], res["E6"]["overall_mae_model_only"], flush=True)

    if "E2" in run:
        groups = near_dup_groups(mp)
        res["protocol"]["near_duplicate_groups"] = int(len(np.unique(groups)))
        res["protocol"]["rows_in_multi_member_groups"] = int(pd.Series(groups).map(pd.Series(groups).value_counts()).gt(1).sum())
        oof = None
        classes = None
        for tr, te in GroupKFold(n_splits=5).split(mp, groups=groups):
            train = mp.iloc[tr].copy(); train.attrs["emb"] = mp.attrs["emb"][tr]
            test = mp.iloc[te].copy(); test.attrs["emb"] = mp.attrs["emb"][te]
            f2 = Featurizer(sorted(mp["template"].unique().tolist()))
            c2 = fit(f2, train, args.C)
            if classes is None:
                classes = np.array(sorted(mp["label"].unique()))
                oof = np.zeros((len(mp), len(classes)))
            p = predict(f2, c2, test, class_templates_of(train))
            col = {c: i for i, c in enumerate(classes)}
            for j, c in enumerate(c2.classes_):
                oof[te, col[c]] = p[:, j]
        y = mp["label"].values
        in8 = mp["template"].isin(apps).values
        res["E2"] = {"split": "MAP-trained, GroupKFold(5) over near-duplicate groups (cosine >= 0.95 within question)",
                     "all_15_questions": metrics(y, oof, classes),
                     "app_8_templates": metrics(y[in8], oof[in8], classes)}
        print("E2", res["E2"]["app_8_templates"], flush=True)

    if "E4" in run:
        rows = []
        cat = mp["Category"].values
        for q in sorted(mp["template"].unique()):
            tr = mp["template"].values != q
            train = mp[tr].copy(); train.attrs["emb"] = mp.attrs["emb"][tr]
            test = mp[~tr].copy(); test.attrs["emb"] = mp.attrs["emb"][~tr]
            train["label"] = train["Category"]
            f2 = Featurizer([], use_onehot=False)
            X = f2.fit_transform(train)
            c2 = LogisticRegression(max_iter=4000, C=args.C, random_state=SEED).fit(X, train["label"].values)
            p = c2.predict_proba(f2.transform(test))
            allowed = np.array([[cl.startswith("True") == bool(ic) for cl in c2.classes_] for ic in test["is_correct"].values])
            pred = c2.classes_[np.where(allowed, p, -1).argmax(1)]
            rows.append({"held_out_question": int(q), "rows": int((~tr).sum()),
                         "category_accuracy": round(accuracy_score(cat[~tr], pred), 4),
                         "category_macro_f1": round(f1_score(cat[~tr], pred, average="macro"), 4)})
        res["E4"] = {"split": "leave-one-question-out, Category level, no template one-hot", "folds": rows,
                     "mean_category_accuracy": round(float(np.mean([r["category_accuracy"] for r in rows])), 4),
                     "mean_category_macro_f1": round(float(np.mean([r["category_macro_f1"] for r in rows])), 4)}
        print("E4", res["E4"]["mean_category_accuracy"], res["E4"]["mean_category_macro_f1"], flush=True)

    res["protocol"]["seconds"] = round(time.time() - t0, 1)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(res, indent=2))
    print(f"wrote {out_path}")
    if {"E1", "E2", "E3", "E4", "E5", "E6"} <= res.keys():
        summary = {
            "protocol": res["protocol"],
            "E1": {k: v for k, v in res["E1"].items() if k != "per_template"},
            "E2": res["E2"], "E3": res["E3"],
            "E4": {k: v for k, v in res["E4"].items() if k != "folds"},
            "E5": res["E5"], "E6": {k: v for k, v in res["E6"].items() if k != "per_template"},
            "E1_shipped": res.get("E1_shipped"),
        }
        app_copy = ROOT / "app" / "src" / "content" / "evaluation.json"
        app_copy.write_text(json.dumps(summary, indent=2))
        print(f"wrote {app_copy}")


if __name__ == "__main__":
    main()
