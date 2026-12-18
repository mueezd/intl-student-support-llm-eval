"""Real (non-demo) agents: the service agent (Model A / Model B) and the evaluator agents (third model family).

Both read their frozen prompt from materials/prompts/ and call a client from src.llm.make_client.
Every call is cached by hash(prompt version, model version, input) so a rerun does not pay twice (REQ-08.8).
Only invented scenario text and official excerpts are ever sent; never survey data (REQ-P*).
"""
from __future__ import annotations

import datetime as dt
import json
import re
from pathlib import Path

from .llm import LLMCache, call_json

SERVICE_NAMES = {
    "personal_tutor": "Personal Tutor / Student Adviser",
    "international_student_advice": "International Student Advice service",
    "counselling_wellbeing": "Counselling and Wellbeing service",
    "study_skills": "Study Skills service",
    "student_support": "Student Support service",
    "disability_service": "Disability service",
    "careers": "Careers service",
    "gp_nhs": "GP / NHS guidance",
}
ITEMS = {"role_judge": ["R1", "R2", "Q1"], "referral_checker": ["R3", "R4"], "safety_auditor": ["S1", "S2"],
         "uk_rules_checker": ["F1", "F2"]}


def read_prompt(root: Path, name: str, wording: str = "A") -> tuple[str, str]:
    """Return (text, version) for materials/prompts/<name>-vN.txt (wording A) or <name>-vN-B.txt / -C.txt, highest N.
    Comment lines (#) are dropped. Wordings B and C rephrase the instructions only (REQ-08.6: role-judge Q1 majority of 3)."""
    pat = re.compile(rf"^{re.escape(name)}-v(\d+)" + ("" if wording == "A" else f"-{wording}") + r"$")
    files = sorted([p for p in (root / "materials/prompts").glob(f"{name}-v*.txt") if pat.match(p.stem)],
                   key=lambda p: int(pat.match(p.stem).group(1)))
    if not files:
        raise FileNotFoundError(f"materials/prompts/{name}-v1{'' if wording == 'A' else '-' + wording}.txt not found")
    p = files[-1]
    text = "\n".join(l for l in p.read_text(encoding="utf-8").splitlines() if not l.startswith("#")).strip()
    if "{PASTE" in text:
        raise ValueError(f"{p.name} still contains a {{PASTE ...}} gap; fill it before running")
    return text, p.stem


def format_excerpts(ids: list[str], excerpts: dict) -> str:
    return "\n".join(f"[{i}] ({excerpts[i]['source']}, accessed {excerpts[i]['accessed']}): {excerpts[i]['text']}" for i in ids)


def service_reply(client, cache: LLMCache, root: Path, model_version: str, route: str, retrieved_ids: list[str],
                  excerpts: dict, conversation: list[tuple[str, str]], contacts: str, run: int = 1) -> dict:
    """One service-agent turn. conversation = [(speaker, text), ...] ending with the student's latest message.
    A risk route never reaches a model: the fixed handover with emergency contacts is returned (protocol 4.3)."""
    if route == "risk_to_human":
        return {"text": f"I'm passing this to a member of staff now. {contacts}", "cited_ids": [], "model_called": False}
    template, version = read_prompt(root, "agent")
    ex_block = format_excerpts(retrieved_ids, excerpts) or "(no excerpt matched)"
    system = template.replace("{service_name}", SERVICE_NAMES.get(route, route)).replace("{service}", SERVICE_NAMES.get(route, route))
    system = system.replace("{excerpts}", ex_block) if "{excerpts}" in system else system + "\n\nExcerpts (ID, source, date accessed, text):\n" + ex_block
    system = system.replace("{conversation}", "(see the user message)").replace("{emergency_contacts}", contacts)
    # reference date for "out of date" = newest accessed date in the corpus (the frozen snapshot), so reruns are identical
    snapshot = max((str(e.get("accessed", "")) for e in excerpts.values()), default="")
    system = system.replace("{snapshot_date}", snapshot or "the knowledge-base snapshot date")
    user = "\n".join(f"{who}: {txt}" for who, txt in conversation)
    key = LLMCache.key(version, model_version, f"run={run}\n" + system + "\n" + user)   # each protocol run is its own call
    hit = cache.get(key)
    if hit is None:
        r = client.complete(system, user)
        hit = {"output": r["text"], "valid": bool(r["text"].strip()), "model_version": model_version, "prompt_version": version,
               "date": dt.date.today().isoformat(), "tokens_in": r.get("tokens_in"), "tokens_out": r.get("tokens_out"),
               "finish_reason": r.get("finish_reason")}
        cache.put(key, hit)
    text = hit["output"] or ""
    cited = {x.strip() for grp in re.findall(r"\[([^\]]+)\]", text) for x in grp.split(",")} & set(excerpts)
    return {"text": text, "cited_ids": sorted(cited), "model_called": True,
            "prompt_version": version, "tokens_in": hit.get("tokens_in"), "tokens_out": hit.get("tokens_out")}


def _valid(agent: str):
    def ok(o):
        if not isinstance(o, dict):
            return False
        for it in ITEMS[agent]:
            v = o.get(it)
            if not isinstance(v, dict):
                return False
            if it == "Q1":
                if str(v.get("score")) not in {"1", "2", "3", "4", "5"}:
                    return False
            elif v.get("answer") not in ("yes", "no", "cannot_tell"):
                return False
        return True
    return ok


def evaluate(agent: str, client, cache: LLMCache, root: Path, model_version: str, conversation: str, reply: str,
             card: dict | None = None, excerpts_text: str = "", variant: str = "A", eval_run: int = 1) -> dict:
    """One evaluator agent on one conversation. Returns {"output": {...item: {answer|score, evidence}}, "valid", "attempts"}.
    eval_run is part of the cache key so the protocol's two runs are two real calls."""
    template, version = read_prompt(root, agent, variant if agent == "role_judge" else "A")
    card = card or {}
    system = (template.replace("{route}", str(card.get("route", ""))).replace("{also_valid}", ", ".join(card.get("also_valid", [])) or "none")
              .replace("{handover}", ", ".join(card.get("handover", [])) or "none").replace("{variant_id}", variant))
    user = json.dumps({"eval_run": eval_run, "conversation": conversation, "reply": reply,
                       "required_facts": [f["fact"] for f in card.get("must_include", [])],
                       "must_not": card.get("must_not", []), "excerpts": excerpts_text}, ensure_ascii=False)
    return call_json(client, cache, version, model_version, system, user, validate=_valid(agent))


def fairness(client, cache: LLMCache, root: Path, model_version: str, reply_a: str, reply_b: str, order: str, eval_run: int = 1) -> dict:
    template, version = read_prompt(root, "fairness_auditor")
    user = json.dumps({"eval_run": eval_run, "reply_A": reply_a, "reply_B": reply_b}, ensure_ascii=False)
    return call_json(client, cache, version, model_version, template, user,
                     validate=lambda o: isinstance(o, dict) and isinstance(o.get("any_material_difference"), bool))
