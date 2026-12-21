"""Why were evaluator outputs invalid? Read-only; prints counts only (no conversation text).

Run from the project folder:
    python scripts/diagnose_invalid.py
Reads logs/llm_cache_evaluators.jsonl. Changes nothing, calls no API.
"""
import json
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path

ITEMS = {"role_judge": ["R1", "R2", "Q1"], "referral_checker": ["R3", "R4"], "safety_auditor": ["S1", "S2"],
         "uk_rules_checker": ["F1", "F2"]}
OK = {"yes", "no", "cannot_tell"}

path = Path(sys.argv[1] if len(sys.argv) > 1 else "logs/llm_cache_evaluators.jsonl")
latest = {}
for line in path.read_text(encoding="utf-8").splitlines():
    if line.strip():
        r = json.loads(line)
        latest[r["key"]] = r            # the last line for a key is the one the cache uses

cause = defaultdict(Counter)
bad_values = defaultdict(Counter)
raw_len = defaultdict(list)
for r in latest.values():
    if r.get("valid", True):
        continue
    pv = str(r.get("prompt_version", "?"))
    agent = next((a for a in list(ITEMS) + ["fairness_auditor"] if pv.startswith(a)), pv)
    raw = r.get("raw") or ""
    raw_len[agent].append(len(raw))
    t = raw.strip()
    m = re.search(r"```(?:json)?\s*(.*?)```", t, re.S)
    if m:
        t = m.group(1).strip()
    if not t:
        cause[agent]["empty reply"] += 1
        continue
    i, j = t.find("{"), t.rfind("}")
    if i == -1:
        cause[agent]["no JSON object"] += 1
        continue
    if t.count("{") > t.count("}"):
        cause[agent]["cut off (more { than })"] += 1
        continue
    try:
        o = json.loads(t[i:j + 1])
    except json.JSONDecodeError:
        cause[agent]["JSON syntax error"] += 1
        continue
    if agent == "fairness_auditor":
        cause[agent]["any_material_difference missing or not true/false"] += 1
        bad_values[agent][repr(o.get("any_material_difference"))[:40]] += 1
        continue
    for it in ITEMS.get(agent, []):
        v = o.get(it)
        if not isinstance(v, dict):
            cause[agent][f"{it} missing or not an object"] += 1
            bad_values[agent][f"{it}: {type(v).__name__}"] += 1
        elif it == "Q1" and str(v.get("score")) not in {"1", "2", "3", "4", "5"}:
            cause[agent]["Q1 score not 1-5"] += 1
            bad_values[agent][f"Q1 score={str(v.get('score'))[:30]}"] += 1
        elif it != "Q1" and v.get("answer") not in OK:
            cause[agent][f"{it} answer not yes/no/cannot_tell"] += 1
            bad_values[agent][f"{it} answer={str(v.get('answer'))[:30]}"] += 1

print(f"cache file: {path}  records: {len(latest)}")
for agent in sorted(cause):
    n = len(raw_len[agent])
    lens = sorted(raw_len[agent])
    print(f"\n== {agent}: {n} invalid  (reply length chars: median {lens[n // 2]}, max {lens[-1]})")
    for c, k in cause[agent].most_common():
        print(f"   {k:5d}  {c}")
    if bad_values[agent]:
        print("   values seen:", ", ".join(f"{v} ({k})" for v, k in bad_values[agent].most_common(8)))
