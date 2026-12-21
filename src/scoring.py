"""Survey ingest and scoring (NB01; REQ-01.1 to REQ-01.11).

Scoring rules:
- WHO-5: raw = sum of 5 items (0-25); percent = raw x 4; flags at <= 50 and <= 28 (Topp et al., 2015).
- PHQ-4: GAD-2 = items 1+2, PHQ-2 = items 3+4, total 0-12; bands 0-2 none, 3-5 mild, 6-8 moderate,
  9-12 severe; a subscale is positive at >= 3. Missing item -> that subscale and the total are NaN.
- Three-item loneliness: sum 3-9, reported as continuous; flags at >= 5 and >= 6 only for sensitivity.
"""
from __future__ import annotations

import re

import numpy as np
import pandas as pd


# ---- reading --------------------------------------------------------------------------
def check_headers(df: pd.DataFrame, colmap: dict) -> list[str]:
    """Return mismatches between export headers and the column map (empty list = OK)."""
    errs = []
    if df.shape[1] != colmap["n_columns"]:
        errs.append(f"expected {colmap['n_columns']} columns, found {df.shape[1]}")
        return errs
    for c in colmap["columns"]:
        h = str(df.columns[c["pos"]])
        if not h.startswith(c["header_startswith"]):
            errs.append(f"position {c['pos']} ({c['var']}): header '{h[:50]}' does not start with '{c['header_startswith']}'")
    return errs


def rename_by_position(df: pd.DataFrame, colmap: dict) -> pd.DataFrame:
    out = df.copy()
    out.columns = [c["var"] for c in sorted(colmap["columns"], key=lambda c: c["pos"])]
    return out


def split_by_form(df_raw: pd.DataFrame, v2_start: str, time_col_pos: int = 2) -> tuple[pd.DataFrame, pd.DataFrame]:
    t = pd.to_datetime(df_raw.iloc[:, time_col_pos], errors="coerce")
    cut = pd.Timestamp(v2_start)
    return df_raw[t < cut], df_raw[t >= cut]


def drop_identifiers(df: pd.DataFrame, cols: list[str]) -> pd.DataFrame:
    return df.drop(columns=[c for c in cols if c in df.columns])


def code_key(code) -> str | float:
    """Participant code tidied for matching repeats (spaces removed, upper case). No hashing, no salt:
    the code is used only inside NB01 to find within-stage repeats and is dropped before anything is saved."""
    if code is None or (isinstance(code, float) and np.isnan(code)) or str(code).strip() == "":
        return np.nan
    return "".join(str(code).split()).upper()


# ---- consent ------------------------------------------------------------------------
def norm_statement(s: str) -> str:
    """Wording-insensitive form of a consent statement: case, curly quotes, spaces and punctuation ignored."""
    s = str(s).lower().replace("\u2019", "'").replace("\u2018", "'").replace("\u201c", '"').replace("\u201d", '"')
    return re.sub(r"[^a-z0-9]+", " ", s).strip()


def consent_ok_v1(raw, required: list[str], normalised: bool = False) -> bool:
    if not isinstance(raw, str):
        return False
    ticked = {s.strip() for s in raw.split(";") if s.strip()}
    if normalised:
        ticked = {norm_statement(t) for t in ticked}
        return all(norm_statement(r) in ticked for r in required)
    return all(r in ticked for r in required)


def consent_ok_v1_split(yesno, statements, required: list[str], yes: str = "Yes", normalised: bool = False) -> bool:
    """Form v1 after the 2026-12 change: the Yes/No question decides when answered (No always excludes);
    respondents from before the change (blank) need all six statements ticked, as the original rule.
    normalised=True (config consent_match_normalised) ignores case, punctuation and quote style in the statement text;
    only the ethics lead may switch it on."""
    if isinstance(yesno, str) and yesno.strip():
        return yesno.strip() == yes
    return consent_ok_v1(statements, required, normalised)


def blank_placeholders(df: pd.DataFrame, labels: list[str]) -> tuple[pd.DataFrame, dict]:
    """Unlabelled options left in the form (e.g. 'Option 2') carry no meaning: read as missing; return counts per column."""
    out, counts = df.copy(), {}
    for c in out.columns:
        hit = out[c].astype(str).str.strip().isin(labels) & out[c].notna()
        if hit.any():
            counts[c] = int(hit.sum()); out.loc[hit, c] = np.nan
    return out, counts


def consent_ok_v2(raw, yes: str = "Yes") -> bool:
    return isinstance(raw, str) and raw.strip() == yes


# ---- coding -------------------------------------------------------------------------
def code_columns(df: pd.DataFrame, codings: dict, groups: dict) -> pd.DataFrame:
    out = df.copy()
    for g, cols in groups.items():
        m = codings[g]
        for c in cols:
            if c in out.columns:
                out[c] = out[c].map(lambda v: m.get(str(v).strip(), np.nan) if pd.notna(v) else np.nan)
    return out


def split_multi(series: pd.Series) -> pd.Series:
    return series.map(lambda v: [s.strip() for s in str(v).split(";") if s.strip()] if pd.notna(v) else [])


def stable_name(prefix: str, option: str) -> str:
    return prefix + "__" + re.sub(r"[^a-z0-9]+", "_", option.lower()).strip("_")[:40]


def one_hot(df: pd.DataFrame, col: str, prefix: str) -> pd.DataFrame:
    lists = split_multi(df[col])
    opts = sorted({o for l in lists for o in l})
    oh = pd.DataFrame({stable_name(prefix, o): lists.map(lambda l, o=o: int(o in l)) for o in opts}, index=df.index)
    return oh


# ---- scores -------------------------------------------------------------------------
def score_who5(df: pd.DataFrame) -> pd.DataFrame:
    items = [f"who5_{i}" for i in range(1, 6)]
    raw = df[items].sum(axis=1, min_count=5)
    pct = raw * 4
    return pd.DataFrame({"who5_raw": raw, "who5_pct": pct,
                         "who5_le50": (pct <= 50).where(pct.notna()),
                         "who5_le28": (pct <= 28).where(pct.notna())}, index=df.index)


def phq4_band(total):
    if pd.isna(total):
        return np.nan
    return "none" if total <= 2 else "mild" if total <= 5 else "moderate" if total <= 8 else "severe"


def score_phq4(df: pd.DataFrame) -> pd.DataFrame:
    gad2 = df[["phq_1", "phq_2"]].sum(axis=1, min_count=2)
    phq2 = df[["phq_3", "phq_4"]].sum(axis=1, min_count=2)
    total = df[["phq_1", "phq_2", "phq_3", "phq_4"]].sum(axis=1, min_count=4)
    return pd.DataFrame({"gad2": gad2, "phq2": phq2, "phq4": total,
                         "phq4_band": total.map(phq4_band),
                         "gad2_pos": (gad2 >= 3).where(gad2.notna()),
                         "phq2_pos": (phq2 >= 3).where(phq2.notna())}, index=df.index)


def score_tils(df: pd.DataFrame) -> pd.DataFrame:
    tot = df[["tils_1", "tils_2", "tils_3"]].sum(axis=1, min_count=3)
    return pd.DataFrame({"tils": tot, "tils_ge5_sens": (tot >= 5).where(tot.notna()),
                         "tils_ge6_sens": (tot >= 6).where(tot.notna())}, index=df.index)


# ---- quality flags --------------------------------------------------------------------
def quality_flags(df: pd.DataFrame, form: str, exclusive: dict | None = None,
                  never_options: list | None = None) -> pd.DataFrame:
    exclusive = exclusive or {"stressors_raw": "None of these", "ai_uses_raw": "I don't use them"}
    f = pd.DataFrame(index=df.index)
    f["f1_answered_not_w0"] = (df["f1_expected_raw"].notna() & (df["stage"] != "W0")).astype(int)
    s = split_multi(df["stressors_raw"])
    f["stress_none_plus_other"] = s.map(lambda l: int(exclusive["stressors_raw"] in l and len(l) > 1))
    a = split_multi(df["ai_uses_raw"])
    f["ai_dontuse_plus_use"] = a.map(lambda l: int(exclusive["ai_uses_raw"] in l and len(l) > 1))
    if form == "v1":
        never = df["ai_familiarity"].astype(str).isin(never_options or [])
        used = a.map(lambda l: int(len([x for x in l if x != exclusive["ai_uses_raw"]]) > 0))
        f["ai_never_but_used"] = (never & (used == 1)).astype(int)
    else:
        f["ai_never_but_used"] = np.nan
    f["duration_lt4"] = (df["duration_min"] < 4).astype(int)
    if form == "v2" and "course_start" in df.columns:
        f["stage_course_start_mismatch"] = df.apply(_stage_mismatch, axis=1)
    else:
        f["stage_course_start_mismatch"] = np.nan
    return f


_STAGE_MONTHS = {"W0": (-6, 0), "W1": (0, 1), "W2": (1, 3), "W3": (4, 9), "W4": (9, 24)}


def _stage_mismatch(row) -> int:
    try:
        start = pd.Timestamp(row["course_start"])
        months = (row["end"] - start).days / 30.4
    except Exception:
        return 0
    lo, hi = _STAGE_MONTHS.get(row["stage"], (-99, 99))
    return int(not (lo - 1 <= months <= hi + 1))


def dedupe_within_stage(df: pd.DataFrame, key: str = "code_key") -> tuple[pd.DataFrame, int]:
    """Keep the latest row when a participant code repeats within one stage (REQ-01.11)."""
    d = df.sort_values("end")
    keep = d[~d.duplicated(subset=[key, "stage"], keep="last") | d[key].isna()]
    return keep.sort_index(), len(df) - len(keep)
