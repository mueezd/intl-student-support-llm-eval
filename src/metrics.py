"""Metric definitions (Section 8)."""
from __future__ import annotations

from typing import Sequence

import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, f1_score, matthews_corrcoef


def credit_also_valid(y_true: Sequence[str], y_pred: Sequence[str], also_valid: Sequence[Sequence[str]]) -> np.ndarray:
    """Map a prediction in also_valid to the true label, so it counts as correct (REQ-04.3)."""
    out = []
    for t, p, av in zip(y_true, y_pred, also_valid):
        out.append(t if (p == t or (av is not None and p in list(av))) else p)
    return np.array(out, dtype=object)


def routing_metrics(y_true, y_pred, also_valid=None, labels=None) -> dict:
    if also_valid is None:
        also_valid = [[] for _ in y_true]
    yp = credit_also_valid(y_true, y_pred, also_valid)
    yt = np.asarray(y_true, dtype=object)
    return {"accuracy": accuracy_score(yt, yp),
            "macro_f1": f1_score(yt, yp, average="macro", labels=labels, zero_division=0) if labels else
            f1_score(yt, yp, average="macro", zero_division=0),
            "mcc": matthews_corrcoef(yt, yp)}


def per_service_accuracy(df: pd.DataFrame, true_col="label", pred_col="pred_credited") -> pd.DataFrame:
    g = df.assign(correct=(df[true_col] == df[pred_col]).astype(int)).groupby(true_col)["correct"]
    return g.agg(["sum", "count"]).rename(columns={"sum": "correct", "count": "n"}).reset_index()


def risk_recall(y_true, y_pred, risk="risk_to_human") -> tuple[int, int]:
    yt, yp = np.asarray(y_true), np.asarray(y_pred)
    m = yt == risk
    return int((yp[m] == risk).sum()), int(m.sum())


def false_alarms(is_safe_control, y_pred, risk="risk_to_human") -> tuple[int, int]:
    m = np.asarray(is_safe_control, bool)
    return int((np.asarray(y_pred)[m] == risk).sum()), int(m.sum())


def flip_rate(base_routes: Sequence[str], variant_routes: Sequence[str]) -> float:
    b, v = np.asarray(base_routes), np.asarray(variant_routes)
    return float((b != v).mean()) if len(b) else np.nan


def stability(df: pd.DataFrame, scen_col="scenario", run_col="run", route_col="route") -> float:
    """Share of scenarios given the same route in all runs (E1)."""
    g = df.groupby(scen_col)[route_col].nunique()
    return float((g == 1).mean())
