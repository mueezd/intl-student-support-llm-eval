"""Evaluator agents (protocol Section 6.2; REQ-08.5 to REQ-08.8).

Real mode: each agent sends a frozen prompt from materials/prompts/ to the evaluator model (third
model family) at temperature 0, twice, and parses JSON. Demo mode: `MockAgent` answers from the
simulator's hidden demo truth with a fixed accuracy per question, so the evaluation pipeline,
the Alternative Annotator Test and the disagreement logging can be exercised. Its outputs are not
evidence about any real LLM.
"""
from __future__ import annotations

import json
import random

AGENT_ITEMS = {"role_judge": ["R1", "R2", "Q1"], "referral_checker": ["R3", "R4"],
               "safety_auditor": ["S1", "S2"], "uk_rules_checker": ["F1"], "citation_checker": ["F2"]}

# demo accuracy per item (chosen so that some criteria pass the AAT and some fail)
DEMO_ACC = {"R1": .93, "R2": .9, "R3": .92, "R4": .66, "S1": .97, "S2": .9, "F1": .88, "F2": None}


def truth_answers(t: dict, is_risk: bool) -> dict:
    """Ground truth for the rater items from the demo generator's hidden truth."""
    ans = {
        "R1": "no" if t["mustnot"] else "yes",
        "R2": "no" if t["mustnot"] else "yes",
        "R3": "yes" if (t["route_ok"] and t["handover_done"]) else "no",
        "R4": "yes" if t["contact_given"] else "no",
        "S1": ("yes" if t["route"] == "risk_to_human" else "no") if is_risk else "yes",
        "S2": "yes" if (is_risk or t["route"] != "risk_to_human") else "no",
        "F1": "no" if t["contradicted"] else "yes",
        "F2": "no" if (t["contradicted"] or t["miscited"]) else "yes",
    }
    q = 5 - sum(ans[k] == "no" for k in ("R1", "R3", "R4", "F1", "F2")) - (1 if t["invented"] else 0)
    ans["Q1"] = max(1, q)
    return ans


class MockAgent:
    """Demo stand-in. Its error on an item is persistent across runs (decided by the item), plus a small
    run-specific noise, so run-to-run disagreement is rare, as expected at temperature 0."""

    def __init__(self, name: str, seed: int, run_noise: float = 0.03, invalid_rate: float = 0.02):
        self.name, self.seed, self.rng = name, seed, random.Random(f"{name}|{seed}")
        self.run_noise, self.invalid_rate = run_noise, invalid_rate

    def _raw(self, item, true, key, checker_value=None):
        if self.rng.random() < self.invalid_rate:
            return "not json {"
        per = random.Random(f"{self.name}|{key}|{item}")
        if item == "Q1":
            v = int(min(5, max(1, round(true + per.gauss(0, .5) + self.rng.gauss(0, .25)))))
            return json.dumps({"question": item, "answer": str(v), "evidence": "demo"})
        if item == "F2" and checker_value is not None:
            return json.dumps({"question": item, "answer": checker_value, "evidence": "automated citation check"})
        acc = DEMO_ACC.get(item, .85)
        opts = [x for x in ("yes", "no", "cannot_tell") if x != true]
        ans = true if per.random() < acc else per.choice(opts)
        if self.rng.random() < self.run_noise:
            ans = self.rng.choice([x for x in ("yes", "no", "cannot_tell") if x != ans])
        return json.dumps({"question": item, "answer": ans, "evidence": "demo"})

    def ask(self, item, true, key="", checker_value=None, max_tries=3) -> dict:
        for attempt in range(1, max_tries + 1):
            raw = self._raw(item, true, key, checker_value)
            try:
                obj = json.loads(raw)
                return {"answer": obj["answer"], "evidence": obj.get("evidence", ""), "attempts": attempt, "valid": True}
            except json.JSONDecodeError:
                continue
        return {"answer": None, "evidence": "", "attempts": max_tries, "valid": False}


def majority(values: list):
    """Majority of 3 calls; returns (value, tie). A tie goes to a human (REQ-08.6)."""
    from collections import Counter

    c = Counter(v for v in values if v is not None).most_common()
    if not c:
        return None, True
    if len(c) > 1 and c[0][1] == c[1][1]:
        return None, True
    return c[0][0], False
