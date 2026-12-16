"""Statistical procedures (Section 9 of the requirements).

- Wilson 95% intervals for proportions (statsmodels).
- Bootstrap that resamples whole scenarios (Section 9.1), vectorised so 10,000 resamples are fast.
- Scenario-level permutation test, p = (C+1)/(N+1) (Section 9.3).
- Alternative Annotator Test (Calderon et al., 2025) with Benjamini-Yekutieli correction (Section 9.2).
- Krippendorff's alpha via the `krippendorff` package (REQ-09.1).
"""
from __future__ import annotations

from typing import Callable, Sequence

import numpy as np
import pandas as pd
from scipy import stats as sps
from statsmodels.stats.multitest import multipletests
from statsmodels.stats.proportion import proportion_confint


# ---- proportions ------------------------------------------------------------------------
def wilson(k: int, n: int, alpha: float = 0.05) -> tuple[float, float, float]:
    if n == 0:
        return (np.nan, np.nan, np.nan)
    lo, hi = proportion_confint(k, n, alpha=alpha, method="wilson")
    return (k / n, float(lo), float(hi))


def wilson_table(df: pd.DataFrame, k_col: str, n_col: str) -> pd.DataFrame:
    out = df.copy()
    res = [wilson(int(k), int(n)) for k, n in zip(out[k_col], out[n_col])]
    out["share"], out["ci_low"], out["ci_high"] = zip(*res) if res else ([], [], [])
    return out


# ---- bootstrap by scenario ------------------------------------------------------------
def group_weights(n_groups: int, n_boot: int, seed: int) -> np.ndarray:
    """B x G matrix: how many times each scenario is drawn in each resample."""
    rng = np.random.default_rng(seed)
    return rng.multinomial(n_groups, np.full(n_groups, 1.0 / n_groups), size=n_boot).astype(float)


def percentile_ci(samples: np.ndarray, alpha: float = 0.05) -> tuple[float, float]:
    s = samples[np.isfinite(samples)]
    if len(s) == 0:
        return (np.nan, np.nan)
    return (float(np.percentile(s, 100 * alpha / 2)), float(np.percentile(s, 100 * (1 - alpha / 2))))


def boot_ratio(groups: Sequence, num: Sequence[float], den: Sequence[float] | None = None,
               n_boot: int = 10000, seed: int = 0, W: np.ndarray | None = None) -> dict:
    """Ratio sum(num)/sum(den) with scenarios resampled whole. den defaults to 1 per row."""
    d = pd.DataFrame({"g": list(groups), "num": np.asarray(num, float),
                      "den": np.ones(len(num)) if den is None else np.asarray(den, float)})
    agg = d.groupby("g", sort=True)[["num", "den"]].sum()
    if W is None:
        W = group_weights(len(agg), n_boot, seed)
    with np.errstate(invalid="ignore", divide="ignore"):
        bs = (W @ agg["num"].values) / (W @ agg["den"].values)
    est = agg["num"].sum() / agg["den"].sum() if agg["den"].sum() else np.nan
    lo, hi = percentile_ci(bs)
    return {"estimate": float(est), "ci_low": lo, "ci_high": hi, "n_groups": len(agg), "n_rows": len(d)}


def confusion_by_group(groups, y_true, y_pred, labels: list[str]) -> tuple[list, np.ndarray]:
    idx = {l: i for i, l in enumerate(labels)}
    gs = sorted(set(groups))
    gi = {g: i for i, g in enumerate(gs)}
    C = np.zeros((len(gs), len(labels), len(labels)))
    for g, t, p in zip(groups, y_true, y_pred):
        C[gi[g], idx[t], idx[p]] += 1
    return gs, C


def macro_f1_from_conf(C: np.ndarray) -> np.ndarray:
    """Macro-F1 over labels present in truth or prediction (same as sklearn's default label set).

    C: (..., L, L), rows = true, cols = predicted.
    """
    tp = np.diagonal(C, axis1=-2, axis2=-1)
    rows, cols = C.sum(-1), C.sum(-2)
    present = (rows + cols) > 0
    with np.errstate(invalid="ignore", divide="ignore"):
        f1 = np.where(present, 2 * tp / np.maximum(rows + cols, 1e-12), 0.0)
    return f1.sum(-1) / np.maximum(present.sum(-1), 1)


def mcc_from_conf(C: np.ndarray) -> np.ndarray:
    t, p = C.sum(-1), C.sum(-2)
    c = np.trace(C, axis1=-2, axis2=-1)
    s = C.sum((-1, -2))
    num = c * s - (t * p).sum(-1)
    den = np.sqrt((s ** 2 - (p ** 2).sum(-1)) * (s ** 2 - (t ** 2).sum(-1)))
    with np.errstate(invalid="ignore", divide="ignore"):
        return np.where(den > 0, num / den, 0.0)


def boot_classification(groups, y_true, y_pred, labels, n_boot=10000, seed=0, W=None) -> dict:
    gs, C = confusion_by_group(groups, y_true, y_pred, labels)
    if W is None:
        W = group_weights(len(gs), n_boot, seed)
    Cb = np.tensordot(W, C, axes=(1, 0))            # B x L x L
    Ct = C.sum(0)
    out = {}
    for name, fn in (("macro_f1", macro_f1_from_conf), ("mcc", mcc_from_conf)):
        lo, hi = percentile_ci(fn(Cb))
        out[name] = float(fn(Ct))
        out[name + "_lo"], out[name + "_hi"] = lo, hi
    acc_b = np.trace(Cb, axis1=1, axis2=2) / Cb.sum((1, 2))
    out["accuracy"] = float(np.trace(Ct) / Ct.sum())
    out["accuracy_lo"], out["accuracy_hi"] = percentile_ci(acc_b)
    return out


# ---- permutation test at scenario level ----------------------------------------------
def scenario_permutation_test(score_fn: Callable[[np.ndarray], float], item_scen: Sequence,
                              scen_label: dict, n_perm: int, seed: int) -> dict:
    """Shuffle labels between scenarios so all texts of one scenario move together.

    score_fn receives an item-level label array and returns a score (e.g. macro-F1).
    p = (C + 1) / (N + 1), C = permutations scoring at least the observed score.
    """
    rng = np.random.default_rng(seed)
    scens = sorted(scen_label)
    labs = np.array([scen_label[s] for s in scens])
    pos = {s: i for i, s in enumerate(scens)}
    item_idx = np.array([pos[s] for s in item_scen])
    observed = float(score_fn(labs[item_idx]))
    null = np.empty(n_perm)
    for b in range(n_perm):
        null[b] = score_fn(rng.permutation(labs)[item_idx])
    c = int((null >= observed).sum())
    return {"observed": observed, "p_value": (c + 1) / (n_perm + 1), "n_perm": n_perm,
            "null_mean": float(null.mean()), "null_95": float(np.percentile(null, 95)), "null": null}


# ---- Alternative Annotator Test (Calderon et al., 2025) ------------------------------
def _align(value, others, kind):
    others = [o for o in others if pd.notna(o)]
    if not others or pd.isna(value):
        return np.nan
    if kind == "categorical":
        return float(np.mean([value == o for o in others]))
    return -float(np.sqrt(np.mean([(float(value) - float(o)) ** 2 for o in others])))


def alt_test(ratings: pd.DataFrame, item_col: str, rater_col: str, value_col: str,
             llm: pd.Series, kind: str = "categorical", epsilon: float = 0.2,
             alpha: float = 0.05) -> dict:
    """Alternative Annotator Test.

    ratings: long table of human ratings (item, rater, value).
    llm: Series indexed by item with the LLM annotation.
    For each rater j: on items j rated, compare the LLM's alignment with the other raters against
    j's alignment with the other raters. W_f = 1 if LLM >= human, W_h = 1 if human >= LLM.
    H0_j: mean(W_f) <= mean(W_h) - epsilon; one-sided paired t-test; Benjamini-Yekutieli across raters.
    omega = share of rejected nulls; pass if omega >= 0.5.
    """
    per_rater = []
    for j, rj in ratings.groupby(rater_col):
        wf, wh = [], []
        for _, row in rj.iterrows():
            i = row[item_col]
            others = ratings[(ratings[item_col] == i) & (ratings[rater_col] != j)][value_col].tolist()
            if len(others) == 0 or i not in llm.index:
                continue
            sf, sh = _align(llm[i], others, kind), _align(row[value_col], others, kind)
            if np.isnan(sf) or np.isnan(sh):
                continue
            wf.append(float(sf >= sh))
            wh.append(float(sh >= sf))
        n = len(wf)
        if n < 2:
            per_rater.append({"rater": j, "n_items": n, "rho_f": np.nan, "rho_h": np.nan, "p": np.nan})
            continue
        d = np.array(wf) - np.array(wh)
        sd = d.std(ddof=1)
        if sd == 0:
            p = 0.0 if d.mean() + epsilon > 0 else 1.0
        else:
            t = (d.mean() + epsilon) / (sd / np.sqrt(n))
            p = float(sps.t.sf(t, df=n - 1))
        per_rater.append({"rater": j, "n_items": n, "rho_f": float(np.mean(wf)), "rho_h": float(np.mean(wh)), "p": p})
    pr = pd.DataFrame(per_rater)
    valid = pr["p"].notna()
    pr["reject"] = False
    if valid.sum() > 0:
        rej, p_adj, _, _ = multipletests(pr.loc[valid, "p"].values, alpha=alpha, method="fdr_by")
        pr.loc[valid, "reject"] = rej
        pr.loc[valid, "p_adj"] = p_adj
    omega = float(pr.loc[valid, "reject"].mean()) if valid.sum() else np.nan
    return {"omega": omega, "rho_f_mean": float(pr["rho_f"].mean()), "passed": bool(omega >= 0.5) if valid.sum() else False,
            "n_raters": int(valid.sum()), "per_rater": pr, "epsilon": epsilon, "method": "fdr_by"}


def aat_preconditions(ratings: pd.DataFrame, item_col: str, rater_col: str, min_raters=3, min_items=50, max_items=100) -> dict:
    n_items = ratings[item_col].nunique()
    n_raters = ratings[rater_col].nunique()
    per_item = ratings.groupby(item_col)[rater_col].nunique()
    ok = n_raters >= min_raters and min_items <= n_items <= max_items and per_item.min() >= 2
    return {"n_items": int(n_items), "n_raters": int(n_raters), "min_raters_per_item": int(per_item.min()),
            "ok": bool(ok)}


# ---- Krippendorff's alpha --------------------------------------------------------------
def kalpha(long: pd.DataFrame, item_col: str, rater_col: str, value_col: str, level: str = "nominal") -> float:
    import krippendorff

    piv = long.pivot_table(index=rater_col, columns=item_col, values=value_col, aggfunc="first")
    data = piv.to_numpy(dtype=float)
    if np.isfinite(data).sum() < 2 or len(np.unique(data[np.isfinite(data)])) < 2:
        return np.nan
    return float(krippendorff.alpha(reliability_data=data, level_of_measurement=level))
