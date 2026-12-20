"""Check the real model set-up on ONE invented scenario before any batch run (protocol 7, step 7).

  python scripts/test_llm.py --list-models     # print the model IDs each key can use (copy one into config/llm.yaml)
  python scripts/test_llm.py                   # router, Model A, Model B and one evaluator on an invented message
  python scripts/test_llm.py --role simulator_A  # one role only

Sends only the invented text below and official excerpts; never survey data. Writes logs/llm_smoke_test.jsonl
(not a frozen file). Costs a handful of calls per role.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.config import check_llm_settings, load_config, load_env, load_yaml  # noqa: E402
from src.llm import LLMCache, list_models, make_client  # noqa: E402
from src.retrieval import BM25  # noqa: E402

INVENTED = ("I'm an invented test student. I got a part-time job offer for 25 hours a week during term. "
            "Can I take it on my Student visa?")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--list-models", action="store_true")
    ap.add_argument("--role", choices=["router_llm", "simulator_A", "simulator_B", "evaluator"])
    a = ap.parse_args()
    cfg, env = load_config(ROOT, apply_models=True), load_env(ROOT)
    if "llm" not in cfg:
        sys.exit("config/llm.yaml is missing: copy it from the project zip")
    roles = cfg["llm"]["roles"]

    if a.list_models:
        done = set()
        for role, r in roles.items():
            if r["provider"] in done:
                continue
            done.add(r["provider"])
            key = env.get(r["key_env"], "")
            if not key:
                print(f"{r['provider']}: {r['key_env']} not set in .env"); continue
            try:
                base = cfg["llm"].get("providers", {}).get(r["provider"], {}).get("base_url")
                ids = list_models(r["provider"], key, base)
                print(f"\n{r['provider']} ({len(ids)} models):\n  " + "\n  ".join(ids))
            except Exception as e:  # noqa: BLE001
                print(f"{r['provider']}: could not list models: {e}")
        return

    problems = check_llm_settings(cfg, env)
    if problems:
        print("Settings to fix first:\n  - " + "\n  - ".join(problems) + "\n")
    from src.agents import evaluate, service_reply
    from src.llm import call_json

    excerpts = {p.stem: load_yaml(p) for p in sorted((ROOT / "materials/guidance_excerpts").glob("*.yaml"))}
    retr = load_yaml(ROOT / "config/retrieval.yaml")
    bm25 = BM25({k: v["text"] for k, v in excerpts.items()}, **retr["bm25"])
    labels = load_yaml(ROOT / "config/answer_key.yaml")["router_labels"]
    cache = LLMCache(ROOT / "logs/llm_smoke_cache.jsonl")
    log = open(ROOT / "logs/llm_smoke_test.jsonl", "a", encoding="utf-8")
    todo = [a.role] if a.role else ["router_llm", "simulator_A", "simulator_B", "evaluator"]
    reply_for_eval, ok_all = None, True
    for role in todo:
        t0 = time.time()
        try:
            client = make_client(cfg, env, role)
            mv = cfg["models"][role]
            if role == "router_llm":
                prompt = (ROOT / "materials/prompts/coord-v1.txt").read_text(encoding="utf-8").replace("{labels}", ", ".join(labels))
                rec = call_json(client, cache, "coord-v1", mv, prompt, INVENTED, lambda o: isinstance(o, dict) and o.get("label") in labels)
                ok = rec["valid"]
                show = rec["output"] if ok else rec.get("raw")
            elif role in ("simulator_A", "simulator_B"):
                ids = [i for i, _ in bm25.top_k(INVENTED, retr["k"])]
                r = service_reply(client, cache, ROOT, mv, "international_student_advice", ids, excerpts, [("Student", INVENTED)],
                                  cfg["emergency_contacts"])
                ok = bool(r["text"]) and bool(r["cited_ids"])
                show = {"retrieved": ids, "cited": r["cited_ids"], "reply": r["text"][:600]}
                reply_for_eval = reply_for_eval or r["text"]
            else:
                rep = reply_for_eval or "Please contact International Student Advice [UKCISA-2026-12-16-02]."
                rec = evaluate("referral_checker", client, cache, ROOT, mv, INVENTED, rep,
                               card={"route": "international_student_advice", "also_valid": [], "handover": []})
                ok = rec["valid"]
                show = rec["output"] if ok else rec.get("raw")
            status = "OK" if ok else "CHECK"
        except Exception as e:  # noqa: BLE001
            ok, status, show = False, "FAILED", str(e)
        ok_all &= ok
        print(f"\n[{status}] {role} ({cfg['llm']['roles'][role]['provider']}, {cfg['models'][role]}) in {time.time() - t0:.1f}s")
        print(json.dumps(show, ensure_ascii=False, indent=1)[:1500])
        log.write(json.dumps({"date": time.strftime("%Y-%m-%dT%H:%M:%S"), "role": role, "status": status, "detail": show}, ensure_ascii=False) + "\n")
    print("\nAll roles OK." if ok_all else "\nFix the roles marked CHECK or FAILED before any batch run.")


if __name__ == "__main__":
    main()
