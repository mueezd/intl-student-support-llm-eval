"""Recover invalid evaluator outputs from the replies already saved in the cache. No API call is made.

    python scripts/salvage_invalid.py                 # report only: what could be recovered, by agent and rule; changes nothing
    python scripts/salvage_invalid.py --infer         # report, also counting the one-way inferences (see src/salvage.py)
    python scripts/salvage_invalid.py --yes [--infer] # back up logs/llm_cache_evaluators.jsonl, then write the recovered records

The rules are in src/salvage.py. Every recovered record is marked 'salvaged' (exact, mapped, partial, inferred), and NB08
Table 4 counts them, so the paper can report how many answers were recovered and how. This changes how outputs are scored
after the run: the team records it as a deviation. Afterwards re-run with cache_only: true in config/llm.yaml.
"""
import datetime as dt
import json
import shutil
import sys
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.salvage import agent_of, salvage  # noqa: E402

infer = "--infer" in sys.argv
path = ROOT / "logs" / "llm_cache_evaluators.jsonl"
if not path.exists():
    sys.exit(f"{path} not found")
lines = [ln for ln in path.read_text(encoding="utf-8").splitlines() if ln.strip()]
latest = {}
for ln in lines:
    r = json.loads(ln)
    latest[r["key"]] = r

res = defaultdict(Counter)
fixed = {}
for k, r in latest.items():
    if r.get("valid", True):
        continue
    a = agent_of(r.get("prompt_version", ""))
    if not r.get("raw"):
        res[a]["no saved reply"] += 1
        continue
    new = salvage(r, infer=infer)
    if new is None:
        res[a]["not recoverable (stays missing)"] += 1
    else:
        res[a][f"recovered: {new['salvaged']}"] += 1
        fixed[k] = new

total_bad = sum(sum(c.values()) for c in res.values())
print(f"invalid records: {total_bad}   recoverable: {len(fixed)}   (inference {'ON' if infer else 'off'})")
for a in sorted(res):
    print(f"\n== {a}")
    for what, n in res[a].most_common():
        print(f"   {n:5d}  {what}")

if "--yes" not in sys.argv:
    print("\nNothing changed. Add --yes to back up the cache and write the recovered records.")
    sys.exit(0)
backup = ROOT / "logs" / "backup"
backup.mkdir(parents=True, exist_ok=True)
copy = backup / f"llm_cache_evaluators.before-salvage.{dt.datetime.now():%Y%m%d-%H%M%S}.jsonl"
shutil.copy2(path, copy)
with open(path, "a", encoding="utf-8") as f:          # appended: the cache reads the last line for each key
    for rec in fixed.values():
        f.write(json.dumps(rec, ensure_ascii=False) + "\n")
print(f"\nBackup: {copy}\nAppended {len(fixed)} recovered record(s). To undo, copy the backup back over the cache file.")
print("Next: set cache_only: true in config/llm.yaml, then python scripts/run_all.py --from NB08")
