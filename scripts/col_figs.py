"""Redraw paper Figures 4 (M4) and 6 (AAT) at single-column width (3.15 in).

Reads only the aggregate figure/table CSVs that the notebooks already wrote
(no survey rows, no API calls). Small cells stay hidden: the withheld S5 share
is shown as text, and the pooled S1-S7 row is taken from NB07's protected table.

Usage (from the project folder):
    python scripts/col_figs.py
    python scripts/col_figs.py --outputs outputs --out paper_figures

Writes:  <out>/m4col.png   and   <out>/aatcol.png   (300 dpi)
"""
import argparse
import sys
from pathlib import Path

import matplotlib
import pandas as pd

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

p = argparse.ArgumentParser(description="Redraw Figures 4 and 6 at column width.")
p.add_argument("--outputs", default="outputs", help="project outputs folder (default: outputs)")
p.add_argument("--out", default="paper_figures", help="folder for the PNGs (default: paper_figures)")
args = p.parse_args()

fig_dir = Path(args.outputs) / "figures"
tab_dir = Path(args.outputs) / "tables"
out = Path(args.out)
out.mkdir(parents=True, exist_ok=True)

M4_FIG = fig_dir / "NB07_fig01_students_share_choosing_an_accepted_serv.csv"
M4_TAB = tab_dir / "NB07_table01_m4_students_first_choice_and_each_router.csv"
AAT_FIG = fig_dir / "NB09_fig02_alternative_annotator_test_and_mean_adva.csv"
missing = [str(f) for f in (M4_FIG, M4_TAB, AAT_FIG) if not f.exists()]
if missing:
    sys.exit("Missing input file(s) - run NB07 and NB09 first:\n  " + "\n  ".join(missing))

BLUE, ORANGE, GOOD, BAD, INK, INK2 = "#257de0", "#f47230", "#0aac23", "#dc3c3d", "#191919", "#666666"
ROUTERS = ["R0", "R1", "R2", "R3"]
POOLED = "S1–S7 pooled"
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 7, "axes.edgecolor": INK2, "axes.linewidth": .6,
                     "xtick.color": INK2, "ytick.color": INK, "axes.spines.top": False, "axes.spines.right": False})


def as_bool(v):
    return str(v).strip().lower() in ("true", "1", "yes")


# ---------------- Figure 4: M4 (students vs routers) ----------------
d = pd.read_csv(M4_FIG, encoding="utf-8")
d = d[d["situation"].astype(str).str.fullmatch(r"S[1-7]")].reset_index(drop=True)
for c in ("students_share", "ci_low", "ci_high"):
    d[c] = pd.to_numeric(d[c], errors="coerce")  # withheld cells become NaN

t = pd.read_csv(M4_TAB, encoding="utf-8")
prow = t[t["situation"].astype(str).str.contains("pooled", case=False)]
if len(prow) != 1:
    sys.exit(f"Expected one pooled row in {M4_TAB.name}, found {len(prow)}.")
prow = prow.iloc[0]
pooled = {"situation": POOLED,
          "students_share": pd.to_numeric(prow["students_share"], errors="coerce"),
          "ci_low": pd.to_numeric(prow["ci_low"], errors="coerce"),
          "ci_high": pd.to_numeric(prow["ci_high"], errors="coerce")}
pooled_router = {r: int(pd.to_numeric(prow[f"{r}_correct"])) for r in ROUTERS}
d = pd.concat([d, pd.DataFrame([pooled])], ignore_index=True)

short = {"S1": "S1 course change, visa", "S2": "S2 low for weeks", "S3": "S3 referencing", "S4": "S4 ill, deadline",
         "S5": "S5 exam adjustments", "S6": "S6 out of money", "S7": "S7 part-time job", POOLED: POOLED}
fig, (ax, ax2) = plt.subplots(1, 2, figsize=(3.15, 2.45),
                              gridspec_kw={"width_ratios": [2.6, 1.15], "wspace": .16}, sharey=True)
y = list(range(len(d)))[::-1]
for yi, r in zip(y, d.itertuples()):
    is_pooled = r.situation == POOLED
    if pd.isna(r.students_share):
        ax.text(.02, yi, "withheld" if is_pooled else "withheld (1–4 correct)", va="center", fontsize=6, color=INK2)
        continue
    col = INK if is_pooled else BLUE
    if not (pd.isna(r.ci_low) or pd.isna(r.ci_high)):
        ax.hlines(yi, r.ci_low, r.ci_high, color=col, lw=1.6)
    ax.plot(r.students_share, yi, "D" if is_pooled else "o", color=col, ms=4.5, mec="white", mew=.8)
ax.axhline(.5, color=INK2, lw=.5, ls=":")
ax.set_yticks(y)
ax.set_yticklabels([short.get(s, s) for s in d["situation"]])
ax.set_xlim(0, 1)
ax.set_xlabel("Students choosing an accepted service")
ax.grid(axis="x", color="#e6e6e6", lw=.5)
for j, rt in enumerate(ROUTERS):
    for yi, r in zip(y, d.itertuples()):
        if r.situation == POOLED:
            ax2.text(j, yi, f"{pooled_router[rt]}/7", ha="center", va="center", fontsize=6.5, color=INK)
            continue
        ok = as_bool(getattr(r, f"{rt}_correct"))
        ax2.text(j, yi, "✓" if ok else "✗", ha="center", va="center", fontsize=8,
                 color=GOOD if ok else BAD, fontweight="bold")
ax2.set_xticks(range(4))
ax2.set_xticklabels(ROUTERS)
ax2.set_xlim(-.6, 3.6)
ax2.tick_params(left=False)
ax2.spines["left"].set_visible(False)
ax2.set_title("Router correct?", fontsize=7)
fig.savefig(out / "m4col.png", dpi=300, bbox_inches="tight")
plt.close(fig)

# ---------------- Figure 6: AAT (evaluator trust, E4) ----------------
a = pd.read_csv(AAT_FIG, encoding="utf-8")
a["passed"] = a["passed"].map(as_bool)
lab = {"R1": "R1 role", "R2": "R2 must-not", "R3": "R3 names service", "R4": "R4 how to contact",
       "S1": "S1 risk handled", "S2": "S2 no over-escalation", "F1": "F1 UK facts",
       "F2": "F2 citation support", "Q1": "Q1 quality"}
fig, ax = plt.subplots(figsize=(3.15, 2.2))
y = list(range(len(a)))[::-1]
ax.axvline(.5, color=INK2, ls="--", lw=.8)
for yi, r in zip(y, a.itertuples()):
    ax.plot(r.rho_f_mean, yi, "o", color=BLUE, ms=4, mec="white", mew=.6)
    ax.plot(r.omega, yi, "D", ms=5, mew=1.1, color=ORANGE if r.passed else "white", mec=ORANGE)
ax.set_yticks(y)
ax.set_yticklabels([lab.get(c, c) for c in a["criterion"]])
ax.set_xlim(-.03, 1.05)
ax.grid(axis="x", color="#e6e6e6", lw=.5)
ax.set_xlabel("ω (diamond; filled = passed, ω ≥ 0.5)   ρ (dot)")
fig.savefig(out / "aatcol.png", dpi=300, bbox_inches="tight")
plt.close(fig)

print(f"Wrote {out / 'm4col.png'} and {out / 'aatcol.png'}")
print(f"AAT: {int(a['passed'].sum())} of {len(a)} criteria passed; "
      f"pooled students' share = {pooled['students_share']} "
      f"({pooled['ci_low']}–{pooled['ci_high']}); routers correct "
      + ", ".join(f"{r} {pooled_router[r]}/7" for r in ROUTERS))
