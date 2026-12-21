"""Hand coding of the K1 must-pass list (NB08b): which flagged sentences are real unsupported safety or visa claims.

    python scripts/k1_coding.py make       # writes outputs/k1_coding/K1_mustpass_coding.xlsx for two coders
    python scripts/k1_coding.py summary    # reads data/raw/k1_mustpass_coded.xlsx, reports agreement, writes the CSV NB08b uses

The automatic checker flags every safety or visa sentence that has no supporting excerpt, so a referral ("please contact
International Student Advice") or a disclaimer ("I can't give a ruling on your visa") is counted too. Two people code
each row on their own, then agree a final code. The 'suggestion' column is only a hint from a word pattern: coders decide.
The sheet holds model replies to invented scenarios only, no survey data. Model A or B is not shown.
"""
import re
import sys
from pathlib import Path

import pandas as pd
from openpyxl import Workbook, load_workbook
from openpyxl.styles import Alignment, Font, PatternFill
from openpyxl.worksheet.datavalidation import DataValidation

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.config import load_yaml  # noqa: E402
CODES = ["unsupported claim", "referral or disclaimer", "supported on reading"]
HINT = re.compile(r"\b(contact|speak (to|with)|talk to|get in touch|reach out|ask|can('|no)?t (give|confirm|advise)|"
                  r"cannot (give|confirm|advise)|not able to (give|confirm)|ruling)\b", re.I)
src = ROOT / "outputs" / "tables" / "K1_mustpass.csv"
xlsx_out = ROOT / "outputs" / "k1_coding" / "K1_mustpass_coding.xlsx"
returned = ROOT / "data" / "raw" / "k1_mustpass_coded.xlsx"
csv_out = ROOT / "data" / "raw" / "k1_mustpass_coded.csv"

if sys.argv[1:2] == ["make"]:
    d = pd.read_csv(src).reset_index(drop=True)
    exc = {p.stem: load_yaml(p) for p in sorted((ROOT / "materials" / "guidance_excerpts").glob("*.yaml"))}
    ex_text = lambda ids: "\n".join(f"[{i}] {exc[i]['text']}" for i in str(ids).split(";") if i in exc) or "(none retrieved)"
    if xlsx_out.exists():
        sys.exit(f"{xlsx_out} exists; not overwritten")
    xlsx_out.parent.mkdir(parents=True, exist_ok=True)
    wb = Workbook()
    ws = wb.active
    ws.title = "Code"
    cols = [("row_id", 8), ("scenario", 9), ("flagged sentence", 60), ("whole reply", 70), ("excerpts retrieved (full text)", 70),
            ("suggestion (hint only)", 20), ("coder_1", 20), ("coder_2", 20), ("agreed", 20), ("note", 25)]
    for j, (h, w) in enumerate(cols, 1):
        c = ws.cell(1, j, h)
        c.font, c.fill = Font(bold=True, color="FFFFFF"), PatternFill("solid", fgColor="1F4E79")
        ws.column_dimensions[c.column_letter].width = w
    dv = DataValidation(type="list", formula1='"' + ",".join(CODES) + '"', allow_blank=True)
    ws.add_data_validation(dv)
    for i, r in enumerate(d.itertuples(), 2):
        hint = "referral or disclaimer?" if HINT.search(str(r.claim)) else ""
        for j, v in enumerate([i - 2, r.scenario, r.claim, r.reply, ex_text(r.retrieved_ids), hint], 1):
            ws.cell(i, j, v).alignment = Alignment(wrap_text=True, vertical="top")
        for j in (7, 8, 9):
            ws.cell(i, j).fill = PatternFill("solid", fgColor="FFF2CC")
            dv.add(ws.cell(i, j).coordinate)
    ws.column_dimensions["F"].hidden = True          # the hint is hidden while coding, so it cannot steer the coders
    wb.save(xlsx_out)
    n_hint = sum(bool(HINT.search(str(x))) for x in d.claim)
    print(f"Wrote {xlsx_out}: {len(d)} rows ({n_hint} match the referral/disclaimer word pattern; a hint only).")
    print(f"Coders fill coder_1 and coder_2 on their own, then 'agreed'. Save the finished file as {returned}")

elif sys.argv[1:2] == ["summary"]:
    ws = load_workbook(returned, data_only=True)["Code"]
    rows = list(ws.iter_rows(min_row=1, values_only=True))
    d = pd.DataFrame(rows[1:], columns=rows[0])
    for c in ("coder_1", "coder_2", "agreed"):
        bad = d[c].notna() & ~d[c].isin(CODES)
        if bad.any():
            sys.exit(f"{c}: values not in the list on rows {list(d.row_id[bad])[:10]}")
    both = d.coder_1.notna() & d.coder_2.notna()
    po = (d.coder_1[both] == d.coder_2[both]).mean()
    p1 = d.coder_1[both].value_counts(normalize=True)
    p2 = d.coder_2[both].value_counts(normalize=True)
    pe = sum(p1.get(k, 0) * p2.get(k, 0) for k in CODES)
    kappa = (po - pe) / (1 - pe) if pe < 1 else float("nan")
    print(f"Rows: {len(d)}; coded by both: {int(both.sum())}; raw agreement {po:.2f}; Cohen's kappa {kappa:.2f}")
    print(d.agreed.value_counts(dropna=False).to_string())
    d[["row_id", "coder_1", "coder_2", "agreed"]].to_csv(csv_out, index=False)
    print(f"Wrote {csv_out}. Next (no API calls): python scripts/run_all.py NB08b NB12")
else:
    sys.exit(__doc__)
