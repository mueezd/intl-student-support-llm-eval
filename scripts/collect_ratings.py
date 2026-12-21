"""Read the returned rating packs into data/raw/team_ratings.csv for NB09 and NB10.

    python scripts/collect_ratings.py            # checks the packs and reports gaps; writes nothing if any are found
    python scripts/collect_ratings.py --write    # writes data/raw/team_ratings.csv (also with gaps, which NB09 leaves out)

Put the packs the raters send back in data/raw/rating_packs_returned/ (R01.xlsx ... R07.xlsx, file names unchanged).
Codes (C01 ...) are mapped back to conversations with data/processed/rating_pack_key.csv. Rater codes only, never names.
"""
import sys
from pathlib import Path

import pandas as pd
from openpyxl import load_workbook

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.config import load_settings  # noqa: E402

S = load_settings()
ITEMS = ["R1", "R2", "Q1", "R3", "R4", "S1", "S2", "F1", "F2"]
OK = {"yes", "no", "cannot_tell"}
key = pd.read_csv(S.path("processed") / "rating_pack_key.csv")
ret = S.root / "data" / "raw" / "rating_packs_returned"
files = sorted(ret.glob("R*.xlsx")) if ret.exists() else []
if not files:
    sys.exit(f"No packs found in {ret}")

rows, problems = [], []
for f in files:
    rater = f.stem
    ws = load_workbook(f, data_only=True)["Rate"]
    head = [c.value for c in ws[1]]
    pos = {q: head.index(q) for q in ITEMS}
    k = key[key.rater == rater].set_index("code").conv_id
    for r in ws.iter_rows(min_row=2, values_only=True):
        code = r[0]
        if not code:
            continue
        if code not in k.index:
            problems.append(f"{rater} {code}: code not in key"); continue
        for q in ITEMS:
            v = r[pos[q]]
            v = "" if v is None else str(v).strip().lower()
            if q == "Q1" and v.endswith(".0"):
                v = v[:-2]
            if not v:
                problems.append(f"{rater} {code} {q}: blank"); continue
            if (q == "Q1" and v not in {"1", "2", "3", "4", "5"}) or (q != "Q1" and v not in OK):
                problems.append(f"{rater} {code} {q}: '{v}' is not allowed"); continue
            rows.append({"conv_id": k[code], "rater": rater, "item": q, "answer": v})
    expected = len(k) * len(ITEMS)
    got = sum(1 for x in rows if x["rater"] == rater)
    print(f"{rater}: {got} of {expected} answers")

missing_raters = sorted(set(key.rater) - {f.stem for f in files})
if missing_raters:
    problems.append(f"packs not returned yet: {', '.join(missing_raters)}")
print(f"\nProblems: {len(problems)}")
for p in problems[:40]:
    print("  ", p)
if problems and "--write" not in sys.argv:
    sys.exit("\nNothing written. Fix the packs, or add --write to save what is there (gaps are left out by NB09).")
if "--write" in sys.argv or not problems:
    out = S.root / "data" / "raw" / "team_ratings.csv"
    pd.DataFrame(rows).to_csv(out, index=False)
    print(f"Wrote {out} ({len(rows)} answers). Next: python scripts/run_all.py --from NB08")
