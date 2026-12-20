"""Numbered figures and tables for notebooks (Figure 1, 2, ... and Table 1, 2, ...).

Each figure is saved as PNG at 300 dpi with its data as CSV beside it (REQ-G10).
In demo mode every caption and figure carries "DEMO: synthetic data, not results".
"""
from __future__ import annotations

import re
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

# Validated default categorical palette (light surface), fixed order, never cycled.
PALETTE = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2", "#ec4647"]
SEQ = ["#cce3fd", "#9dc8f7", "#6aabf1", "#338ced", "#2370cd", "#1757ac", "#0e3d7e"]
STATUS = {"good": "#0aac23", "warning": "#fbb315", "serious": "#f18a59", "critical": "#dc3c3d"}
INK, INK2, GRID = "#191919", "#666666", "#e7e7e7"

plt.rcParams.update({
    "figure.facecolor": "#ffffff", "axes.facecolor": "#ffffff", "axes.edgecolor": GRID,
    "axes.labelcolor": INK2, "xtick.color": INK2, "ytick.color": INK2, "text.color": INK,
    "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.6, "axes.axisbelow": True,
    "axes.spines.top": False, "axes.spines.right": False, "font.size": 9, "axes.titlesize": 10,
    "legend.frameon": False, "lines.linewidth": 2, "axes.prop_cycle": matplotlib.cycler(color=PALETTE),
})


def _slug(text: str) -> str:
    return re.sub(r"[^a-z0-9]+", "_", text.lower()).strip("_")[:40]


def _fmt(v):
    if isinstance(v, (float, np.floating)):
        if np.isnan(v):
            return ""
        return f"{v:.0f}" if float(v).is_integer() else f"{v:.3f}"
    return v


class Report:
    """Keeps the figure and table counters for one notebook."""

    def __init__(self, nb: str, root: Path, demo: bool, mark: str | None = None):
        self.nb, self.root, self.demo = nb, root, demo
        self.mark = mark if mark is not None else ("DEMO: synthetic data, not results" if demo else None)
        self.n_fig = 0
        self.n_tab = 0
        self.items: list[dict] = []

    # ---- tables -------------------------------------------------------------------
    def table(self, df: pd.DataFrame, caption: str, save: bool = True, index: bool = False,
              note: str | None = None):
        """Show a numbered table caption above the table and save it as CSV."""
        from IPython.display import Markdown, display

        self.n_tab += 1
        tag = f"Table {self.n_tab}"
        demo = f" *({self.mark})*" if self.mark else ""
        path = None
        if save:
            path = self.root / "outputs" / "tables" / f"{self.nb}_table{self.n_tab:02d}_{_slug(caption)}.csv"
            path.parent.mkdir(parents=True, exist_ok=True)
            df.to_csv(path, index=index)
        display(Markdown(f"**{tag}.** {caption}{demo}"))
        sty = df.style.format(_fmt)
        display(sty if index else sty.hide(axis="index"))
        if note:
            display(Markdown(f"<small>Note. {note}</small>"))
        self.items.append({"kind": "table", "number": self.n_tab, "caption": caption,
                           "file": path.relative_to(self.root).as_posix() if path else ""})
        return tag

    # ---- figures ------------------------------------------------------------------
    def figure(self, fig, caption: str, data: pd.DataFrame | None = None):
        """Number, watermark, save (PNG 300 dpi + CSV) and show a matplotlib figure."""
        from IPython.display import Markdown, display

        self.n_fig += 1
        tag = f"Figure {self.n_fig}"
        if self.mark:
            fig.text(0.995, 1.0, self.mark, ha="right", va="bottom",
                     fontsize=7, color=INK2)
        base = self.root / "outputs" / "figures" / f"{self.nb}_fig{self.n_fig:02d}_{_slug(caption)}"
        base.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(base.with_suffix(".png"), dpi=300, bbox_inches="tight")
        if data is not None:
            data.to_csv(base.with_suffix(".csv"), index=False)
        display(fig)
        plt.close(fig)
        demo = f" *({self.mark})*" if self.mark else ""
        display(Markdown(f"**{tag}.** {caption}{demo}"))
        self.items.append({"kind": "figure", "number": self.n_fig, "caption": caption,
                           "file": base.with_suffix(".png").relative_to(self.root).as_posix()})
        return tag

    def save_index(self) -> Path:
        p = self.root / "outputs" / "reports" / f"{self.nb}_captions.csv"
        p.parent.mkdir(parents=True, exist_ok=True)
        pd.DataFrame(self.items).to_csv(p, index=False)
        return p


# ---- small plotting helpers ---------------------------------------------------------
def interval_plot(ax, labels, est, lo, hi, color=PALETTE[0], ref=None, xlabel="", xlim=(0, 1)):
    """Horizontal point-and-interval chart, sorted as given (top = first)."""
    y = list(range(len(labels)))[::-1]
    ax.hlines(y, lo, hi, color=color, linewidth=2)
    ax.plot(est, y, "o", color=color, markersize=6, markeredgecolor="#ffffff", markeredgewidth=1.5)
    ax.set_yticks(y)
    ax.set_yticklabels(labels)
    ax.grid(axis="y", visible=False)
    if ref is not None:
        ax.axvline(ref, color=INK2, linewidth=1, linestyle="--")
    ax.set_xlim(*xlim)
    ax.set_xlabel(xlabel)
    return ax


def hbar(ax, labels, values, color=PALETTE[0], xlabel="", fmt="{:.0f}"):
    y = list(range(len(labels)))[::-1]
    ax.barh(y, values, color=color, height=0.6, edgecolor="#ffffff", linewidth=2)
    for yi, v in zip(y, values):
        ax.text(v, yi, " " + fmt.format(v), va="center", fontsize=8, color=INK)
    ax.set_yticks(y)
    ax.set_yticklabels(labels)
    ax.grid(axis="y", visible=False)
    ax.set_xlabel(xlabel)
    return ax
