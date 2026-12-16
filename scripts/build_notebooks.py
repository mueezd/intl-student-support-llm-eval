"""Write notebooks/NB*.ipynb from the cell lists in scripts/nb/nbXX.py.

  python scripts/build_notebooks.py            # all
  python scripts/build_notebooks.py NB04 NB05  # some
"""
from __future__ import annotations

import importlib
import sys
from pathlib import Path

import nbformat

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

# NB09 runs before NB08b because REQ-08b.5 uses NB09's F2 result (Alternative Annotator Test)
ORDER = ["NB00", "NB01", "NB02", "NB03", "NB04", "NB05", "NB06", "NB07", "NB08", "NB09", "NB08b", "NB10", "NB11", "NB12"]
FILES = {"NB00": "NB00_setup_freeze", "NB01": "NB01_survey_ingest", "NB02": "NB02_survey_descriptives",
         "NB03": "NB03_scenarios_splits", "NB04": "NB04_router_comparison_M1", "NB05": "NB05_risk_gate_M2",
         "NB06": "NB06_routing_fairness_M3", "NB07": "NB07_students_vs_system_M4", "NB08": "NB08_generation_evaluators",
         "NB08b": "NB08b_knowledge_grounding_K1", "NB09": "NB09_evaluator_trust_E4", "NB10": "NB10_student_panel_E7",
         "NB11": "NB11_exploratory_survey_models", "NB12": "NB12_report_tables"}


def build(nb: str) -> Path:
    mod = importlib.import_module(f"nb.{nb.lower()}")
    from nb.kit import REFS as ALLREFS
    raw = list(mod.cells())
    out_cells = []
    for kind, src in raw:
        out_cells.append((kind, src))
        if kind == "markdown" and src.startswith("### 1.4 Rationale"):
            used = sorted(set(getattr(mod, "REFS", [])), key=lambda k: ALLREFS[k]["cite"])
            rows = "\n".join(f"| {ALLREFS[k]['cite']} | {ALLREFS[k]['checked']} | {len(ALLREFS[k]['quotes'])} |" for k in used)
            out_cells.append(("markdown", "#### 1.4.1 How the cited sources were checked\n\n"
                              "| Source | Checked in | Quoted passages on file |\n|---|---|---|\n" + rows +
                              "\n\nQuotes are copied exactly from the passage read. Statements marked *design choice* or "
                              "*general statistical knowledge* have no checked source and are labelled as such."))
        if kind == "markdown" and src.startswith("## 2 Setup"):
            out_cells.append(("markdown", "#### 2.1.1 What the setup cell does\n\n"
                              "- loads `config/config.yaml` and the answer key, and fixes the seed;\n"
                              "- prints the mode, and shows a banner in demo mode;\n"
                              "- except in NB00, recomputes the freeze hashes and stops if a frozen file changed;\n"
                              "- loads this notebook's inputs."))
    cells = []
    for kind, src in out_cells:
        cells.append(nbformat.v4.new_markdown_cell(src) if kind == "markdown" else nbformat.v4.new_code_cell(src))
    book = nbformat.v4.new_notebook(cells=cells, metadata={
        "kernelspec": {"name": "python3", "display_name": "Python 3", "language": "python"},
        "language_info": {"name": "python"}})
    out = ROOT / "notebooks" / f"{FILES[nb]}.ipynb"
    nbformat.write(book, out)
    return out


if __name__ == "__main__":
    which = sys.argv[1:] or ORDER
    for nb in which:
        print("wrote", build(nb).relative_to(ROOT))
