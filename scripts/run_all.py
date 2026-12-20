"""Run every notebook top to bottom, headless, with papermill (REQ-G6).

  python scripts/run_all.py            # demo: also generates synthetic data before NB00 and after NB08
  python scripts/run_all.py NB04       # run some notebooks only
  python scripts/run_all.py --from NB08   # run NB08 and every notebook after it (finished LLM calls come from the cache)
Executed copies are written in place (notebooks/), so the outputs can be read. Clear them before any commit:
  python scripts/clear_outputs.py
"""
import subprocess
import sys
import time
from pathlib import Path

import papermill as pm
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
from build_notebooks import FILES, ORDER  # noqa: E402

cfg = yaml.safe_load(open(ROOT / "config/config.yaml", encoding="utf-8"))
mode = cfg["mode"]
default = ["NB00", "NB01", "NB02"] if cfg.get("scope", "full") == "survey_only" else ORDER
args = sys.argv[1:]
if args[:1] == ["--from"]:
    if len(args) < 2 or args[1] not in default:
        sys.exit(f"--from needs one of: {' '.join(default)}")
    args = default[default.index(args[1]):]
which = args or default
if mode == "demo" and not sys.argv[1:]:  # only on a full run
    subprocess.run([sys.executable, str(ROOT / "scripts/make_demo_data.py"), "--stage", "pre"], check=True)
waiting = []
for nb in which:
    path = ROOT / "notebooks" / f"{FILES[nb]}.ipynb"
    t = time.time()
    try:
        pm.execute_notebook(str(path), str(path), cwd=str(ROOT / "notebooks"), kernel_name="python3", progress_bar=False)
    except pm.PapermillExecutionError as e:
        if "WAITING:" in str(e):   # a notebook that needs human input not yet collected: not an error, carry on
            msg = str(e)[str(e).index("WAITING:"):].splitlines()[0]
            waiting.append(nb); print(f"{nb}: {msg}", flush=True); continue
        raise
    print(f"{nb}: ok in {time.time() - t:.0f}s", flush=True)
    if nb == "NB08" and mode == "demo":
        subprocess.run([sys.executable, str(ROOT / "scripts/make_demo_data.py"), "--stage", "post"], check=True)
if waiting:
    print(f"Waiting for human input: {', '.join(waiting)}. Re-run them once the files they name are in place.")
