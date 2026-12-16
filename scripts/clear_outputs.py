"""Clear all notebook outputs before a commit (REQ-G7). Same effect as jupyter nbconvert --clear-output --inplace."""
from pathlib import Path
import nbformat

for p in sorted((Path(__file__).resolve().parents[1] / "notebooks").glob("*.ipynb")):
    nb = nbformat.read(p, as_version=4)
    for c in nb.cells:
        if c.cell_type == "code":
            c.outputs, c.execution_count = [], None
        c.metadata.pop("papermill", None); c.metadata.pop("execution", None)
    nb.metadata.pop("papermill", None)
    nbformat.write(nb, p)
    print("cleared", p.name)
