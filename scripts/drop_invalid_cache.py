"""Let NB08 ask the evaluator again for the outputs that were invalid after 3 tries.

Invalid results are cached too, so re-running NB08 alone only reads them back. This script removes ONLY the invalid
records from logs/llm_cache_evaluators.jsonl (valid ones stay, so they cost nothing again). A copy of the full file is
saved first in logs/backup/.

    python scripts/drop_invalid_cache.py          # shows what would be removed and a cost estimate; changes nothing
    python scripts/drop_invalid_cache.py --yes    # makes the backup, then removes the invalid records

Run scripts/diagnose_invalid.py first and fix the cause, or the same outputs will fail again (and cost again).
"""
import datetime as dt
import json
import shutil
import sys
from collections import Counter
from pathlib import Path

COST_PER_CALL = 0.013     # measured on this project's run, 19-20 Dec 2026 (about 1,400 tokens in, 250 out)
COST_LONG = 0.020         # rough upper figure if replies get longer after raising max_tokens (estimate, not measured)

path = Path("logs/llm_cache_evaluators.jsonl")
if not path.exists():
    sys.exit(f"{path} not found: run this from the project folder")

lines = path.read_text(encoding="utf-8").splitlines()
latest = {}
for ln in lines:
    if ln.strip():
        r = json.loads(ln)
        latest[r["key"]] = r
bad_keys = {k for k, r in latest.items() if not r.get("valid", True)}
by_agent = Counter(str(latest[k].get("prompt_version", "?")).split("-v")[0] for k in bad_keys)

print(f"records: {len(latest)}   invalid: {len(bad_keys)}")
for a, n in by_agent.most_common():
    print(f"   {n:5d}  {a}")
print(f"Each invalid record is one call, tried up to 3 times again. Estimated cost: "
      f"${len(bad_keys) * COST_PER_CALL:.2f} to ${len(bad_keys) * COST_LONG * 3:.2f} "
      f"(low = all pass first time; high = every one needs 3 tries at a longer length). Estimate only.")

if "--yes" not in sys.argv:
    print("\nNothing changed. Add --yes to make the backup and remove the invalid records.")
    sys.exit(0)

backup = Path("logs/backup")
backup.mkdir(parents=True, exist_ok=True)
copy = backup / f"llm_cache_evaluators.{dt.datetime.now():%Y%m%d-%H%M%S}.jsonl"
shutil.copy2(path, copy)
kept = [ln for ln in lines if ln.strip() and json.loads(ln)["key"] not in bad_keys]
path.write_text("\n".join(kept) + "\n", encoding="utf-8")
print(f"\nBackup: {copy}\nRemoved {len(lines) - len(kept)} line(s); kept {len(kept)}. Now re-run NB08 onwards:")
print("   python scripts/run_all.py --from NB08")
