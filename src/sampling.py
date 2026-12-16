"""Rating and panel samples (REQ-08.9, REQ-08.10)."""
from __future__ import annotations

import numpy as np
import pandas as pd


def rating_sample(convs: pd.DataFrame, seed: int, size: int = 60, per_model: int = 30, min_role: int = 12,
                  min_type: int = 6, max_tries: int = 10000) -> tuple[pd.DataFrame, dict]:
    """Rejection sampling: 30 per model, each role >= 12, each scenario type >= 6.

    convs needs columns conv_id, model, role, type. Returns the sample and a log of the draw.
    """
    rng = np.random.default_rng(seed)
    models = sorted(convs["model"].unique())
    for attempt in range(1, max_tries + 1):
        parts = [convs[convs["model"] == m].sample(per_model, random_state=int(rng.integers(0, 2**31 - 1)))
                 for m in models]
        s = pd.concat(parts)
        if len(s) != size:
            continue
        ok_role = s["role"].value_counts().reindex(sorted(convs["role"].unique()), fill_value=0).min() >= min_role
        ok_type = s["type"].value_counts().reindex(sorted(convs["type"].unique()), fill_value=0).min() >= min_type
        if ok_role and ok_type:
            return s.reset_index(drop=True), {"seed": seed, "attempts": attempt, "met": True}
    raise RuntimeError(f"No sample met the quotas in {max_tries} tries (seed {seed})")


def assign_raters(sample_ids: list[str], raters: list[str], per_item: int, seed: int) -> pd.DataFrame:
    """Balanced assignment: each item gets `per_item` different raters; loads differ by at most 1.
    Each rater's order is randomised (blinding, protocol Section 8)."""
    rng = np.random.default_rng(seed)
    load = {r: 0 for r in raters}
    rows = []
    for item in sample_ids:
        order = sorted(raters, key=lambda r: (load[r], rng.random()))
        for r in order[:per_item]:
            rows.append({"conv_id": item, "rater": r})
            load[r] += 1
    df = pd.DataFrame(rows)
    df["position"] = df.groupby("rater").cumcount()
    df["position"] = df.groupby("rater")["position"].transform(lambda s: rng.permutation(len(s)))
    return df.sort_values(["rater", "position"]).reset_index(drop=True)


def panel_sample(rating: pd.DataFrame, seed: int, size: int = 40) -> pd.DataFrame:
    """Draw from the rating sample, excluding every risk-cue conversation."""
    pool = rating[rating["type"] != "risk_cue"]
    if len(pool) < size:
        raise RuntimeError(f"Only {len(pool)} non-risk conversations in the rating sample; need {size}")
    return pool.sample(size, random_state=seed).reset_index(drop=True)
