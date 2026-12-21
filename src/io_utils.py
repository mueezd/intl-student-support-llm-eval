"""Hashing, freeze manifest, safe writing and small-cell suppression (REQ-00.4, REQ-G4, REQ-G11)."""
from __future__ import annotations

import datetime as dt
import hashlib
import json
from pathlib import Path
from typing import Iterable

import numpy as np
import pandas as pd

WRITABLE = ("data/interim", "data/processed", "logs", "outputs")


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def frozen_files(root: Path) -> list[Path]:
    """Every file the freeze check covers (REQ-00.4)."""
    files = [root / "config" / n for n in
             ("answer_key.yaml", "answer_key_review.csv", "keywords.yaml", "risk_wording.yaml", "retrieval.yaml")]
    for sub in ("materials/scenarios/core", "materials/scenarios/routing_only", "materials/guidance_excerpts",
                "materials/kp_tests", "materials/prompts"):
        files += sorted((root / sub).glob("*.yaml")) + sorted((root / sub).glob("*.txt"))
    return [f for f in files if f.exists()]


def write_manifest(root: Path, extra: dict | None = None) -> dict:
    out = {"created": dt.datetime.now().isoformat(timespec="seconds"),
           "files": {f.relative_to(root).as_posix(): sha256_file(f) for f in frozen_files(root)}}
    if extra:
        out["settings"] = extra
    p = root / "outputs" / "reports" / "freeze_manifest.json"
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(out, indent=2), encoding="utf-8")
    return out


def check_manifest(root: Path) -> list[str]:
    """Return the files that changed after freezing. Notebooks stop if the list is not empty."""
    p = root / "outputs" / "reports" / "freeze_manifest.json"
    if not p.exists():
        raise FileNotFoundError("Run NB00 first: freeze_manifest.json is missing")
    man = json.loads(p.read_text(encoding="utf-8"))["files"]
    changed = []
    for rel, h in man.items():
        f = root / rel
        if not f.exists() or sha256_file(f) != h:
            changed.append(rel)
    now = {f.relative_to(root).as_posix() for f in frozen_files(root)}
    changed += sorted(now - set(man))
    return changed


def add_manifest_setting(root: Path, name: str, value) -> None:
    """Record a setting fixed after NB00 (e.g. the M2 gate from NB05) in the freeze manifest, with the time it was recorded.
    File hashes are not touched, so the freeze check of later notebooks is unchanged. NB00 rewrites the manifest, so a
    re-run of NB00 needs a re-run of the notebook that adds the setting."""
    p = root / "outputs" / "reports" / "freeze_manifest.json"
    man = json.loads(p.read_text(encoding="utf-8"))
    man.setdefault("settings", {})[name] = value
    man["settings"][f"{name}_recorded"] = dt.datetime.now().isoformat(timespec="seconds")
    p.write_text(json.dumps(man, indent=2), encoding="utf-8")


def manifest_setting(root: Path, name: str):
    p = root / "outputs" / "reports" / "freeze_manifest.json"
    return json.loads(p.read_text(encoding="utf-8")).get("settings", {}).get(name)


def assert_writable(root: Path, path: Path) -> None:
    rel = Path(path).resolve().relative_to(root.resolve()).as_posix()  # forward slashes on Windows too
    if not rel.startswith(WRITABLE):
        raise PermissionError(f"Notebooks may not write to {rel} (REQ-G4)")


def save_parquet(root: Path, df: pd.DataFrame, path: Path) -> Path:
    assert_writable(root, path)
    path.parent.mkdir(parents=True, exist_ok=True)
    df.to_parquet(path, index=False)
    return path


def save_csv(root: Path, df: pd.DataFrame, path: Path) -> Path:
    assert_writable(root, path)
    path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(path, index=False)
    return path


def write_jsonl(root: Path, rows: Iterable[dict], path: Path) -> int:
    assert_writable(root, path)
    path.parent.mkdir(parents=True, exist_ok=True)
    n = 0
    with open(path, "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
            n += 1
    return n


def read_jsonl(path: Path) -> list[dict]:
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def suppress_small(df: pd.DataFrame, count_cols: list[str], k: int = 5) -> pd.DataFrame:
    """Show counts below k as '<k' (REQ-G11). Zero stays 0, because zero reveals no person.

    Returns an object-typed copy suitable for export.
    """
    out = df.copy()
    for c in count_cols:
        out[c] = out[c].astype(object)
        mask = out[c].apply(lambda v: isinstance(v, (int, float)) and 0 < v < k)
        out.loc[mask, c] = f"<{k}"
    return out


HIDDEN = "—"   # a count of 5 or more withheld so that a hidden count cannot be worked out by subtraction


def _small(v, k):
    return isinstance(v, (int, float, np.integer, np.floating)) and not pd.isna(v) and 0 < v < k


def protect_small(df: pd.DataFrame, count_cols: list[str], k: int = 5, linked: dict | None = None,
                  complement: str | None = None, group_col: str | None = None) -> pd.DataFrame:
    """suppress_small, plus two protections it lacks (REQ-G11).

    linked: {count column: [columns worked out from it]}. When the count is hidden, those columns (shares, intervals)
        are blanked in that row, because share x n gives the count back.
    complement: "row" when a row's count cells add up to a known total (say-do table), "column" when a column's cells
        within a group (group_col) add up to a known total (sample profile). If exactly one cell is hidden there, the
        smallest other non-zero cell is withheld too (shown as "—"), so the hidden one cannot be found by subtraction.
    """
    src = df.reset_index(drop=True)
    small = pd.DataFrame({c: [_small(v, k) for v in src[c]] for c in count_cols})
    extra = pd.DataFrame(False, index=src.index, columns=count_cols)

    def _complement(cells):                 # cells: list of (row, col) in one total
        hid = [rc for rc in cells if small.at[rc]]
        if len(hid) != 1:
            return
        rest = [rc for rc in cells if not small.at[rc] and isinstance(src.at[rc], (int, float, np.integer, np.floating))
                and not pd.isna(src.at[rc]) and src.at[rc] > 0]
        if rest:
            extra.at[min(rest, key=lambda rc: src.at[rc])] = True

    if complement == "row":
        for i in src.index:
            _complement([(i, c) for c in count_cols])
    elif complement == "column":
        groups = src.groupby(group_col).groups.values() if group_col else [src.index]
        for idx in groups:
            for c in count_cols:
                _complement([(i, c) for i in idx])

    out = src.copy()
    for c in count_cols:
        out[c] = out[c].astype(object)
        out.loc[small[c], c] = f"<{k}"
        out.loc[extra[c], c] = HIDDEN
    for c, cols in (linked or {}).items():
        hide = small[c] | extra[c]
        for d in cols:
            if d in out:
                out[d] = out[d].astype(object)
                out.loc[hide, d] = ""
    out.index = df.index
    return out


def hidden_rows(df: pd.DataFrame, count_col: str, k: int = 5) -> pd.Series:
    """True where a count of 1 to k-1 would be hidden (for masking figures)."""
    return df[count_col].apply(lambda v: _small(v, k))


def no_small_cells(df: pd.DataFrame, count_cols: list[str], k: int = 5) -> bool:
    for c in count_cols:
        for v in df[c]:
            if isinstance(v, (int, float)) and 0 < v < k:
                return False
    return True


# ---- pooled rows (REQ-G11) -------------------------------------------------------------------------------------
# A pooled row (say "S1–S7 pooled") adds up its component rows. If one component's count is hidden as "<5" but the
# pooled count and the other components' counts are shown, the hidden count is the pooled count minus the rest.
# The same holds for a pooled share or interval printed to 3 decimals: with a known n it gives the pooled count back.
# protect_pooled withholds the pooled count and rounds the pooled share and interval only as far as needed for every
# hidden component to have at least two possible values; failing that, it blanks them.

def _wilson(k, n):
    from src.stats import wilson
    return wilson(int(k), int(n))


def _pooled_key(shown_sum, combo, n_total, dec):
    s, lo, hi = _wilson(shown_sum + sum(combo), n_total)
    return (round(s, dec), round(lo, dec), round(hi, dec))


def _ambiguous(group, n_hidden):
    return len(group) > 0 and all(len({c[j] for c in group}) >= 2 for j in range(n_hidden))


def _pooled_choice(shown_sum, true_combo, n_total, k, decimals):
    """Pick the rounding without letting the choice depend on the hidden value: at each number of decimals, combinations
    that print the same pooled triple form a group; a group is printed only if every hidden cell has >= 2 values in it,
    and the combinations it covers are removed before trying fewer decimals. So a reader who knows this rule learns
    only the group. Returns (decimals or None, the group the reader can narrow the hidden values down to)."""
    from itertools import product
    remaining = list(product(range(1, k), repeat=len(true_combo)))
    for dec in decimals:
        groups = {}
        for c in remaining:
            groups.setdefault(_pooled_key(shown_sum, c, n_total, dec), []).append(c)
        ok = {key: g for key, g in groups.items() if _ambiguous(g, len(true_combo))}
        key = _pooled_key(shown_sum, true_combo, n_total, dec)
        if key in ok:
            return dec, ok[key]
        covered = {c for g in ok.values() for c in g}
        remaining = [c for c in remaining if c not in covered]
    return None, remaining


def protect_pooled(out: pd.DataFrame, raw: pd.DataFrame, pooled_mask, component_mask, count_col: str, n_col: str,
                   share_cols: list[str], k: int = 5, decimals=(2, 1)) -> tuple[pd.DataFrame, str]:
    """Apply after protect_small. out = its result; raw = the table before it (same index).
    share_cols = [share, ci_low, ci_high] of the pooled row. Returns (table, note)."""
    pooled_mask = pd.Series(pooled_mask, index=raw.index).astype(bool)
    component_mask = pd.Series(component_mask, index=raw.index).astype(bool)
    comp = raw[component_mask]
    hid = comp[count_col].apply(lambda v: _small(v, k))
    if not hid.any() or not pooled_mask.any():
        return out, ""
    out = out.copy()
    out[count_col] = out[count_col].astype(object)
    for c in share_cols:
        out[c] = out[c].astype(object)
    shown_sum = int(comp.loc[~hid, count_col].sum())
    true_combo = tuple(int(v) for v in comp.loc[hid, count_col])
    notes = []
    for i in raw.index[pooled_mask]:
        out.at[i, count_col] = HIDDEN
        dec, group = _pooled_choice(shown_sum, true_combo, int(raw.at[i, n_col]), k, decimals)
        if dec is None:
            for c in share_cols:
                out.at[i, c] = ""
            notes.append("pooled count and share withheld" + ("" if _ambiguous(group, len(true_combo))
                         else " (CHECK BY HAND: the withholding itself may narrow a hidden count down)"))
        else:
            for c in share_cols:
                out.at[i, c] = round(float(raw.at[i, c]), dec)
            notes.append(f"pooled count withheld and pooled share rounded to {dec} decimals")
    return out, "; ".join(sorted(set(notes)))


def pooled_leak(d: pd.DataFrame, pooled_mask, component_mask, count_col: str, n_col: str, share_cols: list[str],
                k: int = 5) -> str | None:
    """Check an exported table (read with dtype=str): can a hidden component count be worked out from the pooled row?
    Returns a reason, or None if not."""
    pooled_mask = pd.Series(pooled_mask, index=d.index).astype(bool)
    component_mask = pd.Series(component_mask, index=d.index).astype(bool)
    comp = d[component_mask]
    hidden = comp[count_col].isin([f"<{k}", HIDDEN])
    if not (comp[count_col] == f"<{k}").any() or not pooled_mask.any():
        return None
    if (comp.loc[hidden, count_col] == HIDDEN).any():   # a secondary-withheld component: subtraction no longer exact
        return None
    shown = pd.to_numeric(comp.loc[~hidden, count_col], errors="coerce")
    if shown.isna().any():
        return None
    for i in d.index[pooled_mask]:
        if pd.notna(pd.to_numeric(d.at[i, count_col], errors="coerce")):
            return "pooled count shown beside a hidden component count"
        vals = [d.at[i, c] for c in share_cols]
        if any(pd.isna(v) or str(v).strip() == "" for v in vals):
            continue
        dec = max(len(str(v).split(".")[1]) if "." in str(v) else 0 for v in vals)
        key = tuple(round(float(v), dec) for v in vals)
        from itertools import product
        n_h, n_t, ss = int(hidden.sum()), int(float(d.at[i, n_col])), int(shown.sum())
        group = [c for c in product(range(1, k), repeat=n_h) if _pooled_key(ss, c, n_t, dec) == key]
        if not _ambiguous(group, n_h):
            return f"pooled share at {dec} decimals gives a hidden component count back"
    return None
