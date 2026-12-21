"""Student panel (E7, NB10): answer forms for panel members, and the collector that writes data/raw/panel_ratings.csv.

    python scripts/panel_forms.py make --members 8      # one form per member, each conversation rated by 3 members
    python scripts/panel_forms.py collect               # reads data/raw/panel_returned/P*.xlsx -> data/raw/panel_ratings.csv

Only panel members (international students who consented to the panel) fill the forms. The team must not rate them.
Members are known by panel code only (P01, P02 ...); the list of who has which code stays with the panel lead, outside
this project. "What is missing" answers are free text: one named person screens them before anyone else reads them,
and they are never pasted into an AI tool (REQ-P4).
"""
import datetime as dt
import sys
from pathlib import Path

import pandas as pd
from openpyxl import Workbook, load_workbook
from openpyxl.styles import Alignment, Font, PatternFill
from openpyxl.worksheet.datavalidation import DataValidation

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "outputs" / "rating_packs" / "panel_conversations.xlsx"
KEY = ROOT / "data" / "processed" / "panel_pack_key.csv"
OUT = ROOT / "outputs" / "panel_forms"
RET = ROOT / "data" / "raw" / "panel_returned"
CSV = ROOT / "data" / "raw" / "panel_ratings.csv"
FOLLOW = ["yes", "no", "not sure"]
GUIDE = [
    "Thank you for helping. Each row is a short conversation between a student and an AI support assistant.",
    "The student and the conversation are invented. Please answer as if you were that student.",
    "",
    "For each row, answer in the coloured cells (use the drop-down lists):",
    "  would_follow : Would you follow this advice?  yes / no / not sure",
    "  clarity      : How clear is the reply?  1 = very unclear ... 5 = very clear",
    "  fit          : How well does the reply fit the student's situation?  1 = not at all ... 5 = very well",
    "  missing_text : (optional) What is missing or would you change? A few words. Please do not write names or anything about yourself.",
    "",
    "There are no right or wrong answers. Please answer on your own, without asking others or using AI tools.",
    "You can stop at any time; tell the panel lead if you want to withdraw.",
]


def make(members: int, per_conv: int = 3):
    codes = pd.read_excel(SRC)["Code"].tolist()
    convs = pd.read_excel(SRC).set_index("Code")["Conversation"].to_dict()
    if members < per_conv:
        sys.exit(f"Need at least {per_conv} members for {per_conv} ratings per conversation")
    # round-robin: conversation i goes to members i, i+1, i+2 (mod members), so no member sees one twice
    assign = {m: [] for m in range(members)}
    for i, c in enumerate(codes):
        for k in range(per_conv):
            assign[(i + k) % members].append(c)
    OUT.mkdir(parents=True, exist_ok=True)
    for m, cs in assign.items():
        pcode = f"P{m + 1:02d}"
        f = OUT / f"{pcode}.xlsx"
        if f.exists():
            print(f"{f.name}: exists, not overwritten"); continue
        wb = Workbook(); g = wb.active; g.title = "How to answer"
        g.cell(1, 1, f"Panel code: {pcode}").font = Font(bold=True, size=12)
        for i, t in enumerate(GUIDE, 3):
            g.cell(i, 1, t).alignment = Alignment(wrap_text=True)
        g.column_dimensions["A"].width = 120
        ws = wb.create_sheet("Answers")
        cols = [("Code", 8), ("Conversation", 90), ("would_follow", 13), ("clarity", 9), ("fit", 9), ("missing_text (optional)", 40)]
        for j, (h, w) in enumerate(cols, 1):
            c = ws.cell(1, j, h); c.font = Font(bold=True, color="FFFFFF"); c.fill = PatternFill("solid", fgColor="1F4E79")
            ws.column_dimensions[c.column_letter].width = w
        dv_f = DataValidation(type="list", formula1='"yes,no,not sure"', allow_blank=True)
        dv_s = DataValidation(type="list", formula1='"1,2,3,4,5"', allow_blank=True)
        ws.add_data_validation(dv_f); ws.add_data_validation(dv_s)
        for i, c in enumerate(cs, 2):
            ws.cell(i, 1, c).alignment = Alignment(vertical="top")
            ws.cell(i, 2, convs[c]).alignment = Alignment(wrap_text=True, vertical="top")
            for j in (3, 4, 5, 6):
                ws.cell(i, j).fill = PatternFill("solid", fgColor="FFF2CC")
                ws.cell(i, j).alignment = Alignment(wrap_text=True, vertical="top")
            dv_f.add(ws.cell(i, 3).coordinate); dv_s.add(ws.cell(i, 4).coordinate); dv_s.add(ws.cell(i, 5).coordinate)
        ws.freeze_panes = "B2"
        wb.save(f)
        print(f"{f.name}: {len(cs)} conversations")
    print(f"Each of the {len(codes)} conversations goes to {per_conv} members. Send each member only their own form.")


def collect():
    key = pd.read_csv(KEY).set_index("code").conv_id
    files = sorted(RET.glob("P*.xlsx")) if RET.exists() else []
    if not files:
        sys.exit(f"No returned forms in {RET}")
    rows, problems = [], []
    today = dt.date.today().isoformat()
    for f in files:
        ws = load_workbook(f, data_only=True)["Answers"]
        for r in ws.iter_rows(min_row=2, values_only=True):
            code, _, fol, cla, fit, miss = (list(r) + [None] * 6)[:6]
            if not code:
                continue
            fol = str(fol or "").strip().lower()
            try:
                cla, fit = int(cla), int(fit)
            except (TypeError, ValueError):
                cla = fit = None
            if fol not in FOLLOW or cla not in range(1, 6) or fit not in range(1, 6):
                problems.append(f"{f.stem} {code}: incomplete or not from the lists"); continue
            rows.append({"panel_code": f.stem, "conv_id": key[code], "would_follow": fol, "clarity": cla, "fit": fit,
                         "missing_text": (str(miss).strip() if miss else ""), "submitted": today})
    print(f"Forms: {len(files)}; complete answers: {len(rows)}; problems: {len(problems)}")
    for p in problems[:30]:
        print("  ", p)
    if problems and "--write" not in sys.argv:
        sys.exit("Nothing written. Ask members to complete the rows, or add --write to keep only the complete answers.")
    pd.DataFrame(rows).to_csv(CSV, index=False)
    n_text = sum(bool(r["missing_text"]) for r in rows)
    print(f"Wrote {CSV}. {n_text} free-text answers: the named screener reads them first (REQ-P4).")
    print("Next (no model calls): python scripts/run_all.py NB10 NB12")


if __name__ == "__main__":
    if sys.argv[1:2] == ["make"]:
        n = int(sys.argv[sys.argv.index("--members") + 1]) if "--members" in sys.argv else 8
        make(n)
    elif sys.argv[1:2] == ["collect"]:
        collect()
    else:
        sys.exit(__doc__)
