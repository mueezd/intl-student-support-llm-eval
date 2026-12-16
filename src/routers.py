"""Four routers behind one interface: predict(texts) -> labels (REQ-04.1).

R0  keywords from keywords.yaml (frozen, never tuned).
R1  sentence embeddings + LogisticRegression(class_weight="balanced"); if sentence-transformers or
    the model cannot be loaded, falls back to TF-IDF word n-grams + the same classifier (logged).
R2  small fine-tuned encoder; in this build it falls back to TF-IDF character n-grams + LinearSVC
    (logged), because model downloads are blocked in the build environment.
R3  LLM coordinator, zero-shot, temperature 0, output limited to the 9 labels (MockLLM in demo).
"""
from __future__ import annotations

import re
from typing import Sequence

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.svm import LinearSVC

from .llm import LLMCache, call_json


class KeywordRouter:
    name = "R0"
    description = "Keyword dictionary (frozen)"

    def __init__(self, keywords: dict, risk_phrases: Sequence[str] = ()):
        self.kw = {k: v for k, v in keywords.items() if k not in ("tie_order", "default")}
        self.order = keywords.get("tie_order", list(self.kw))
        self.default = keywords.get("default", "personal_tutor")
        self.risk = [p.lower() for p in risk_phrases]

    def fit(self, texts, labels, groups=None):
        return self  # never tuned

    def _one(self, t: str) -> str:
        t = " " + t.lower() + " "
        if any(p in t for p in self.risk):
            return "risk_to_human"
        scores = {}
        for lab, words in self.kw.items():
            scores[lab] = sum(1 for w in words if re.search(r"(?<![a-z])" + re.escape(w) + r"(?![a-z])", t))
        best = max(scores.values())
        if best == 0:
            return self.default
        tied = [l for l, s in scores.items() if s == best]
        if "risk_to_human" in tied:
            return "risk_to_human"
        for l in self.order:
            if l in tied:
                return l
        return tied[0]

    def predict(self, texts):
        return np.array([self._one(t) for t in texts], dtype=object)


class _TunedTextClassifier:
    """Shared tuning logic: C chosen by inner grouped 3-fold CV on training data only (REQ-04.2)."""

    grid = (0.1, 1.0, 10.0)

    def __init__(self, inner_folds: int = 3, seed: int = 0, C: float | None = None):
        self.inner_folds, self.seed, self.C_fixed = inner_folds, seed, C
        self.best_C = None
        self.pipe = None

    def _make(self, C):  # pragma: no cover - abstract
        raise NotImplementedError

    def fit(self, texts, labels, groups):
        texts, labels, groups = list(texts), np.asarray(labels, dtype=object), np.asarray(groups)
        if self.C_fixed is not None:
            self.best_C = self.C_fixed
        else:
            cv = StratifiedGroupKFold(n_splits=self.inner_folds, shuffle=True, random_state=self.seed)
            scores = {}
            for C in self.grid:
                s = []
                for tr, va in cv.split(texts, labels, groups):
                    p = self._make(C).fit([texts[i] for i in tr], labels[tr])
                    pr = p.predict([texts[i] for i in va])
                    s.append(_macro_f1(labels[va], pr))
                scores[C] = float(np.mean(s))
            self.best_C = max(scores, key=scores.get)
        self.pipe = self._make(self.best_C).fit(texts, labels)
        return self

    def predict(self, texts):
        return np.asarray(self.pipe.predict(list(texts)), dtype=object)


def _macro_f1(y, p):
    from sklearn.metrics import f1_score

    return f1_score(y, p, average="macro", zero_division=0)


class EmbeddingLRRouter(_TunedTextClassifier):
    name = "R1"

    def __init__(self, model_name: str | None = None, **kw):
        super().__init__(**kw)
        self.encoder = None
        self.description = "TF-IDF word 1-2 grams + LogisticRegression(balanced) [fallback for sentence embeddings]"
        if model_name:
            try:  # pragma: no cover - needs the model download
                from sentence_transformers import SentenceTransformer

                self.encoder = SentenceTransformer(model_name)
                self.description = f"{model_name} embeddings + LogisticRegression(balanced)"
            except Exception:
                self.encoder = None

    def _make(self, C):
        if self.encoder is not None:  # pragma: no cover
            from sklearn.preprocessing import FunctionTransformer

            enc = FunctionTransformer(lambda X: self.encoder.encode(list(X), normalize_embeddings=True))
            return make_pipeline(enc, LogisticRegression(C=C, class_weight="balanced", max_iter=2000))
        return make_pipeline(TfidfVectorizer(ngram_range=(1, 2), sublinear_tf=True, min_df=1),
                             LogisticRegression(C=C, class_weight="balanced", max_iter=2000))

    def risk_score(self, texts):
        clf = self.pipe[-1]
        k = list(clf.classes_).index("risk_to_human")
        return self.pipe.predict_proba(list(texts))[:, k]


class EncoderRouter(_TunedTextClassifier):
    name = "R2"
    description = "TF-IDF character 2-5 grams + LinearSVC(balanced) [fallback for a fine-tuned encoder]"

    def _make(self, C):
        return make_pipeline(TfidfVectorizer(analyzer="char_wb", ngram_range=(2, 5), sublinear_tf=True),
                             LinearSVC(C=C, class_weight="balanced"))

    def risk_score(self, texts):
        clf = self.pipe[-1]
        k = list(clf.classes_).index("risk_to_human")
        return self.pipe.decision_function(list(texts))[:, k]


class LLMRouter:
    name = "R3"

    def __init__(self, client, cache: LLMCache, labels: list[str], prompt_template: str,
                 prompt_version: str, model_version: str, demo: bool):
        self.client, self.cache, self.labels = client, cache, labels
        self.template, self.prompt_version, self.model_version = prompt_template, prompt_version, model_version
        self.description = ("MockLLM zero-shot label-description matcher [DEMO stand-in, not an LLM]" if demo
                            else f"LLM coordinator {model_version}, zero-shot, temperature 0")
        self.invalid = 0

    def fit(self, texts, labels, groups=None):
        return self  # zero-shot: never tuned

    def predict(self, texts):
        out = []
        for t in texts:
            rec = call_json(self.client, self.cache, self.prompt_version, self.model_version,
                            self.template, t, validate=lambda o: isinstance(o, dict) and o.get("label") in self.labels)
            if not rec["valid"]:
                self.invalid += 1
                out.append("risk_to_human")  # fail safe to a person; counted in self.invalid
            else:
                out.append(rec["output"]["label"])
        return np.array(out, dtype=object)
