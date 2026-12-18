"""Helpers to write notebooks as lists of cells (markdown and code)."""
from __future__ import annotations

import sys
import textwrap
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from src.refs import REFS, reference_list  # noqa: E402


def md(s: str) -> tuple:
    return ("markdown", textwrap.dedent(s).strip("\n"))


def code(s: str) -> tuple:
    return ("code", textwrap.dedent(s).strip("\n"))


def Q(key: str, i: int = 0) -> str:
    """Inline quotation with citation and how it was checked."""
    r = REFS[key]
    paren = r["cite"].replace(" (", ", ").rstrip(")")
    return f"“{r['quotes'][i]}” ({paren}; {r['checked']})"


def C(key: str) -> str:
    return REFS[key]["cite"]


def P(key: str) -> str:
    """Parenthetical form, e.g. 'Calderon, Reichart & Dror, 2025'."""
    return REFS[key]["cite"].replace(" (", ", ").rstrip(")")


def header(nb: str, title: str, purpose: str, experiments: str, inputs: str, outputs: str, owner: str, reqs: str,
           priority: str) -> tuple:
    return md(f"""
    # {nb}: {title}

    | Field | Detail |
    |---|---|
    | Purpose | {purpose} |
    | Experiments | {experiments} |
    | Inputs | {inputs} |
    | Outputs | {outputs} |
    | Owner | {owner} |
    | Requirements | {reqs} |
    | Priority | {priority} |
    | Protocol / requirements | Pilot Experimental Process v1.4 · Notebook Implementation Requirements v2.1 |

    > **Mode.** In `demo` mode every input is synthetic and made by `scripts/make_demo_data.py`. Numbers, tables and figures
    > then show that the code runs; they are **not results**. Set `mode: real` in `config/config.yaml` only after ethics approval.
    """)


def intro(strategy: str, reason: str, significance: str, rationale: str) -> list:
    return [
        md("## 1 Introduction"),
        md("### 1.1 Strategy\n\n" + textwrap.dedent(strategy).strip()),
        md("### 1.2 Reason\n\n" + textwrap.dedent(reason).strip()),
        md("### 1.3 Significance\n\n" + textwrap.dedent(significance).strip()),
        md("### 1.4 Rationale\n\n" + textwrap.dedent(rationale).strip()),
    ]


def setup(nb: str, n: int = 2, freeze: bool = True, extra: str = "") -> list:
    fz = """
    from src.io_utils import check_manifest
    changed = check_manifest(S.root)
    if changed:
        raise RuntimeError(f"Frozen files changed after NB00: {changed[:5]} ... Re-run NB00 only if the team agreed the change.")
    print("Freeze check: no frozen file changed since NB00.")
    """ if freeze else ""
    base = textwrap.dedent(f"""
        import sys, pathlib, json, warnings
        sys.path.insert(0, str(pathlib.Path.cwd().parent))
        warnings.filterwarnings("ignore", category=UserWarning)
        import numpy as np, pandas as pd
        import matplotlib.pyplot as plt
        from IPython.display import display, Markdown
        from src.config import load_settings, load_yaml
        from src.report import Report, PALETTE, SEQ, STATUS, INK, INK2, interval_plot, hbar
        S = load_settings()
        R = Report("{nb}", S.root, S.demo, S.watermark)
        SEED = S.seed
        pd.set_option("display.max_colwidth", 80)
        print(f"mode={{S.cfg['mode']}}  seed={{SEED}}  root={{S.root.name}}")
        if S.demo:
            display(Markdown("> **DEMO MODE: synthetic data. Nothing below is a result.**"))
        elif S.watermark:
            display(Markdown(f"> **{{S.watermark.upper()}}.** Checks that need a person's sign-off warn instead of stopping."))
        """).strip()
    src = base + "\n" + textwrap.dedent(fz).strip() + "\n" + textwrap.dedent(extra).strip()
    return [
        md(f"## {n} Setup\n\n### {n}.1 Settings, seed and freeze check\n\nAll settings come from `config/config.yaml` (REQ-G2). "
           "The seed is fixed and logged (REQ-G3). Later notebooks stop if a frozen file changed after NB00 (REQ-00.4)."),
        ("code", src.strip()),
    ]


def assertions(n: int, body: str, reqs: str) -> list:
    return [md(f"## {n} Assertions\n\nThe last code cell runs this notebook's checks from requirements Section 11 ({reqs}). "
               "Any failure stops the notebook (REQ-G5)."),
            ("code", textwrap.dedent(body).strip() + "\nR.save_index()\nprint('All assertions passed.')")]


def references(keys: list[str], n: int) -> tuple:
    return md(f"## {n} References\n\nEach source below was read in this project. *Full text* means the quoted passage was "
              "found in the paper's full text; *abstract* means only the abstract was read; *docs* is official software "
              "documentation. Quotes are exact. Where a design choice has no published source, the text says so.\n\n"
              + reference_list(keys))
