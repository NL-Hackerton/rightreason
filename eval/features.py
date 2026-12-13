"""Shared feature extraction and label utilities for training, evaluation and export.

Feature order (contract with the browser classifier, see app/src/ml/classifier.ts):
  [word tf-idf | char_wb tf-idf | sentence embedding | template one-hot | is_correct]
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.sparse import csr_matrix, hstack
from sklearn.feature_extraction.text import TfidfVectorizer

ROOT = Path(__file__).resolve().parents[1]
ITEMS_PATH = ROOT / "app" / "src" / "content" / "items.json"
TOKEN_PATTERN = r"(?u)\b\w+\b"


def load_items() -> list[dict]:
    return json.loads(ITEMS_PATH.read_text())["items"]


def app_templates() -> list[int]:
    return [it["template"] for it in load_items()]


def load_embeddings(prefix: str, ids: list) -> np.ndarray:
    meta = json.loads(Path(prefix + ".json").read_text())
    emb = np.fromfile(prefix + ".f32", dtype=np.float32).reshape(meta["n"], meta["dim"])
    order = {str(k): i for i, k in enumerate(meta["ids"])}
    return emb[[order[str(k)] for k in ids]]


def load_map(path: str, emb_prefix: str) -> pd.DataFrame:
    df = pd.read_csv(path)
    df["Misconception"] = df["Misconception"].fillna("NA")
    df["label"] = df["Category"] + ":" + df["Misconception"]
    df["template"] = df["QuestionId"].astype(int)
    df["is_correct"] = df["Category"].str.startswith("True").astype(int)
    df["text"] = df["StudentExplanation"].fillna("").astype(str)
    df.attrs["emb"] = load_embeddings(emb_prefix, df["row_id"].tolist())
    return df


def load_synthetic(path: str, emb_prefix: str) -> pd.DataFrame:
    df = pd.read_json(path, lines=True)
    df["is_correct"] = df["label"].str.startswith("True").astype(int)
    df["template"] = df["template"].astype(int)
    df.attrs["emb"] = load_embeddings(emb_prefix, df["id"].tolist())
    return df


class Featurizer:
    def __init__(self, templates: list[int], word_max: int = 8000, char_max: int = 12000,
                 use_onehot: bool = True, use_embedding: bool = True, use_tfidf: bool = True):
        self.templates = list(templates)
        self.use_onehot = use_onehot
        self.use_embedding = use_embedding
        self.use_tfidf = use_tfidf
        self.word = TfidfVectorizer(ngram_range=(1, 2), min_df=2, max_features=word_max, sublinear_tf=True,
                                    token_pattern=TOKEN_PATTERN, lowercase=True)
        self.char = TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 4), min_df=3, max_features=char_max,
                                    sublinear_tf=True, lowercase=True)

    def _dense(self, df: pd.DataFrame) -> np.ndarray:
        parts = []
        if self.use_embedding:
            parts.append(df.attrs["emb"])
        if self.use_onehot:
            parts.append((df["template"].values[:, None] == np.array(self.templates)[None, :]).astype(np.float32))
        parts.append(df["is_correct"].values.astype(np.float32)[:, None])
        return np.hstack(parts)

    def fit_transform(self, df: pd.DataFrame):
        parts = []
        if self.use_tfidf:
            parts += [self.word.fit_transform(df["text"]), self.char.fit_transform(df["text"])]
        parts.append(csr_matrix(self._dense(df)))
        return hstack(parts).tocsr()

    def transform(self, df: pd.DataFrame):
        parts = []
        if self.use_tfidf:
            parts += [self.word.transform(df["text"]), self.char.transform(df["text"])]
        parts.append(csr_matrix(self._dense(df)))
        return hstack(parts).tocsr()


def allowed_mask(classes: np.ndarray, templates: np.ndarray, is_correct: np.ndarray,
                 class_templates: dict[str, set[int]]) -> np.ndarray:
    """Boolean [rows x classes]: a class is allowed if it was seen for the row's template and its
    True/False prefix matches whether the chosen answer is correct."""
    prefix_true = np.array([c.startswith("True") for c in classes])
    m = np.zeros((len(templates), len(classes)), dtype=bool)
    for j, c in enumerate(classes):
        ok_t = np.isin(templates, list(class_templates.get(c, set())))
        ok_c = (is_correct == 1) == prefix_true[j]
        m[:, j] = ok_t & ok_c
    return m


def masked_proba(proba: np.ndarray, mask: np.ndarray) -> np.ndarray:
    p = np.where(mask, proba, 0.0)
    s = p.sum(1, keepdims=True)
    fallback = np.where(mask, 1.0, 0.0)
    fallback = fallback / np.maximum(fallback.sum(1, keepdims=True), 1)
    return np.where(s > 0, p / np.maximum(s, 1e-12), fallback)


def quantize_int8(coef: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Per-class symmetric int8 quantisation used for the browser model: returns (int8 weights, scales)."""
    coef = coef.astype(np.float32)
    scale = np.abs(coef).max(axis=1, keepdims=True) / 127.0
    q = np.clip(np.round(coef / scale), -127, 127).astype(np.int8)
    return q, scale


def use_int8_weights(clf) -> None:
    """Replace a fitted LogisticRegression's coefficients with their int8-quantised values (as shipped)."""
    q, scale = quantize_int8(clf.coef_)
    clf.coef_ = (q.astype(np.float32) * scale).astype(np.float64)


def class_templates_of(df: pd.DataFrame) -> dict[str, set[int]]:
    return {lab: set(g["template"].unique().tolist()) for lab, g in df.groupby("label")}
