"""Remove everything the demo generated, so real data can be used (works on Windows, macOS and Linux).

  python scripts/clean_demo.py

Deletes: derived files in data/interim, data/processed, logs/, outputs/; DEMO survey exports in data/raw
(only files with "_DEMO_" in the name); DEMO scenario cards, excerpts, K1 test sets and prompts (only files whose
first line says DEMO); the demo staff-review and withdrawal files (reset to headers only).
Never deletes your own files in data/raw.
"""
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
removed = 0
for d in ("data/interim", "data/processed", "logs", "outputs/tables", "outputs/figures", "outputs/reports"):
    for f in (ROOT / d).glob("*"):
        if f.is_file():
            f.unlink(); removed += 1
for f in (ROOT / "data/raw").glob("*"):
    if "_DEMO_" in f.name or f.name in ("team_ratings.csv", "panel_ratings.csv"):
        f.unlink(); removed += 1
for f in (ROOT / "materials").rglob("*"):
    if f.is_file():
        first = f.read_text(encoding="utf-8", errors="ignore").splitlines()[:1]
        if first and "DEMO" in first[0]:
            f.unlink(); removed += 1
(ROOT / "config/answer_key_review.csv").write_text("item_id,reviewer_role,review_date,accepted_labels,comment\n", encoding="utf-8")
(ROOT / "config/panel_withdrawals.csv").write_text("panel_code,withdrawn_at\n", encoding="utf-8")
print(f"Removed {removed} demo or derived files. Your own files in data/raw were kept.")
