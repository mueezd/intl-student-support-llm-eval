"""Recover evaluator answers from replies already saved in the cache, without a new API call (deviation, 20 Dec 2026).

An evaluator output was "invalid" when the whole JSON did not parse or one value was outside the allowed set. The last
reply of the three tries is kept in the cache record ("raw"). This module reads that reply again under written rules:

  exact      every item is present and allowed once obvious spelling is normalised ("Yes" -> "yes", "cannot tell" ->
             "cannot_tell", Q1 "4/5" or 4.0 -> "4").
  mapped     an item says not applicable ("not_applicable", "n/a", "N/A", "not applicable"): read as cannot_tell, which
             the analysis already leaves out, and which raters are told to use for an item that does not apply.
  partial    the reply was cut off: items whose object is complete in the text are kept; the rest stay missing.
  inferred   (only with infer=True) a cut-off reply whose own complete entries settle the answer one way:
             fairness: a listed difference with "matters": true -> any_material_difference = true;
             UK rules: a listed claim with verdict "contradicted" -> F1 = "no". The opposite is never inferred.

Nothing is ever invented: an item with no answer in the saved reply stays missing.
"""
from __future__ import annotations

import json
import re

ITEMS = {"role_judge": ["R1", "R2", "Q1"], "referral_checker": ["R3", "R4"], "safety_auditor": ["S1", "S2"],
         "uk_rules_checker": ["F1", "F2"]}
ALLOWED = {"yes", "no", "cannot_tell"}
NA = {"not_applicable", "n/a", "na", "n_a", "not_applicable.", "notapplicable", "not_relevant"}


def agent_of(prompt_version: str) -> str:
    pv = str(prompt_version)
    for a in list(ITEMS) + ["fairness_auditor"]:
        if pv.startswith(a):
            return a
    return pv


def _clean(raw: str) -> str:
    t = (raw or "").strip()
    m = re.search(r"```(?:json)?\s*(.*?)(```|$)", t, re.S)
    if m:
        t = m.group(1).strip()
    return t.replace("\u201c", '"').replace("\u201d", '"')


def norm_answer(v):
    """Return (value, how) or (None, None)."""
    if v is None:
        return None, None
    s = re.sub(r"[\s\-]+", "_", str(v).strip().lower()).rstrip(".")
    if s in ALLOWED:
        return s, "exact"
    if s in ("can't_tell", "cant_tell", "cannot_be_told", "cannot_determine", "can_not_tell"):
        return "cannot_tell", "exact"
    if s in NA or s.replace("_", "") in {x.replace("_", "") for x in NA}:
        return "cannot_tell", "mapped"
    return None, None


def norm_score(v):
    if v is None or isinstance(v, bool):
        return None
    m = re.fullmatch(r"\s*([1-5])(?:\.0+)?\s*(?:/\s*5)?\s*", str(v))
    return m.group(1) if m else None


def _items_from_text(t: str, agent: str) -> dict:
    """Complete item objects found in a (possibly cut-off) reply."""
    out = {}
    for it in ITEMS[agent]:
        m = re.search(rf'"{it}"\s*:\s*(\{{[^{{}}]*\}})', t, re.S)
        if not m:
            continue
        try:
            out[it] = json.loads(m.group(1))
        except json.JSONDecodeError:
            continue
    return out


def _complete_objects(t: str, key: str) -> list[dict]:
    """Complete {...} objects inside the list under key (for cut-off fairness or claims lists)."""
    m = re.search(rf'"{key}"\s*:\s*\[(.*)', t, re.S)
    objs = []
    for o in re.findall(r"\{[^{}]*\}", m.group(1) if m else ""):
        try:
            objs.append(json.loads(o))
        except json.JSONDecodeError:
            pass
    return objs


def salvage(record: dict, infer: bool = False) -> dict | None:
    """A new cache record if something could be recovered, else None. The original reply stays in 'raw'."""
    agent = agent_of(record.get("prompt_version", ""))
    t = _clean(record.get("raw") or "")
    if not t:
        return None
    try:
        i, j = t.find("{"), t.rfind("}")
        obj = json.loads(t[i:j + 1]) if i != -1 and j > i else None
        cut = False
    except json.JSONDecodeError:
        obj, cut = None, True
    if obj is None:
        cut = True

    if agent == "fairness_auditor":
        val = obj.get("any_material_difference") if isinstance(obj, dict) else None
        how = None
        if isinstance(val, str) and val.strip().lower() in ("true", "false", "yes", "no"):
            val, how = val.strip().lower() in ("true", "yes"), "exact"
        elif isinstance(val, bool):
            how = "exact"
        elif infer and any(d.get("matters") is True for d in _complete_objects(t, "differences")):
            val, how = True, "inferred"
        if how is None:
            return None
        diffs = obj.get("differences", []) if isinstance(obj, dict) else _complete_objects(t, "differences")
        out = {"differences": diffs, "any_material_difference": val}
        return {**record, "output": out, "valid": True, "salvaged": how,
                "salvage_note": "recovered from the saved reply (src/salvage.py)"}

    if agent not in ITEMS:
        return None
    src = obj if isinstance(obj, dict) else _items_from_text(t, agent)
    out, hows = {}, set()
    for it in ITEMS[agent]:
        v = src.get(it)
        if not isinstance(v, dict):
            continue
        if it == "Q1":
            sc = norm_score(v.get("score"))
            if sc:
                out[it] = {"score": sc, "evidence": v.get("evidence", "")}
                hows.add("exact")
        else:
            a, how = norm_answer(v.get("answer"))
            if a:
                out[it] = {"answer": a, "evidence": v.get("evidence", "")}
                hows.add(how)
    if agent == "uk_rules_checker" and "F1" not in out and infer:
        if any(str(c.get("verdict", "")).lower() == "contradicted" for c in _complete_objects(t, "claims")):
            out["F1"] = {"answer": "no", "evidence": "inferred: a listed claim is contradicted"}
            hows.add("inferred")
    if not out:
        return None
    level = ("partial" if (cut or len(out) < len(ITEMS[agent])) else
             "inferred" if "inferred" in hows else "mapped" if "mapped" in hows else "exact")
    if "inferred" in hows and level == "partial":
        level = "partial+inferred"
    return {**record, "output": out, "valid": True, "salvaged": level,
            "salvage_note": "recovered from the saved reply (src/salvage.py)"}
