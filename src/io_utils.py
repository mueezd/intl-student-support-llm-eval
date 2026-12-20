"""Hashing, freeze manifest, safe writing and small-cell suppression (REQ-00.4, REQ-G4, REQ-G11)."""
from __future__ import annotations

import datetime as dt
import hashlib
import json
from pathlib import Path
from typing import Iterable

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


def no_small_cells(df: pd.DataFrame, count_cols: list[str], k: int = 5) -> bool:
    for c in count_cols:
        for v in df[c]:
            if isinstance(v, (int, float)) and 0 < v < k:
                return False
    return True
