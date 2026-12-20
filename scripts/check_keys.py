"""Check every API key in .env: is it accepted by its provider? Free: it only asks each provider for its model list.

  python scripts/check_keys.py

Prints OK / INVALID KEY / NO CREDIT / ... for each key, and how many models the key can see.
Never prints the key itself. A key that is OK here can still fail on a real call if the account has no credit:
run python scripts/test_llm.py next for a real (tiny) call through each role.
"""
from __future__ import annotations

import json
import sys
import urllib.error
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.config import load_env  # noqa: E402

# key name in .env -> (provider, models URL, how the key is sent)
CHECKS = {
    "GEMINI_API_KEY": ("Gemini (Google)", "https://generativelanguage.googleapis.com/v1beta/models?pageSize=200", "x-goog-api-key"),
    "DEEPSEEK_API_KEY": ("DeepSeek", "https://api.deepseek.com/models", "bearer"),
    "OPENAI_API_KEY": ("ChatGPT (OpenAI)", "https://api.openai.com/v1/models", "bearer"),
    "ANTHROPIC_API_KEY": ("Claude (Anthropic)", "https://api.anthropic.com/v1/models?limit=100", "x-api-key"),
    "KIMI_API_KEY": ("Kimi (Moonshot)", "https://api.moonshot.ai/v1/models", "bearer"),
    "XAI_API_KEY": ("Grok (xAI)", "https://api.x.ai/v1/models", "bearer"),
}
MEANING = {400: "BAD REQUEST (key format wrong?)", 401: "INVALID KEY (wrong, mistyped or deleted)",
           402: "NO CREDIT (top up the account)", 403: "NOT ALLOWED (key restricted, region or account not verified)",
           404: "NOT FOUND (wrong address; for Kimi, a China-site key needs api.moonshot.cn)",
           429: "RATE LIMITED or OUT OF QUOTA (wait a minute, check billing)"}


def check(name: str, key: str) -> tuple[str, str]:
    label, url, how = CHECKS[name]
    headers = {"user-agent": "intl-student-support-llm-eval/key-check"}
    if how == "bearer":
        headers["authorization"] = f"Bearer {key}"
    else:
        headers[how] = key
    if how == "x-api-key":
        headers["anthropic-version"] = "2023-06-01"
    try:
        with urllib.request.urlopen(urllib.request.Request(url, headers=headers), timeout=30) as r:
            data = json.loads(r.read().decode("utf-8"))
        rows = data.get("models") or data.get("data") or []
        ids = [(m.get("name", "").removeprefix("models/") or m.get("id", "")) for m in rows]
        return "OK", f"{len(ids)} models visible, e.g. {', '.join(sorted(ids)[:3])}"
    except urllib.error.HTTPError as e:
        detail = e.read().decode("utf-8", "replace")[:160].replace(key, "<key>")
        return f"FAILED {e.code}", f"{MEANING.get(e.code, 'provider error')} | {detail}"
    except Exception as e:  # noqa: BLE001
        return "FAILED", f"could not reach {label} ({type(e).__name__}: {str(e)[:120]}). Check internet, VPN or proxy"


def main():
    env = load_env(ROOT)
    if not (ROOT / ".env").exists():
        sys.exit("No .env file in the project folder. Copy .env.example to .env and paste your keys in.")
    found = False
    for name, (label, _, _) in CHECKS.items():
        key = (env.get(name) or "").strip()
        if not key:
            print(f"  -      {label:20} {name} is empty in .env (fine if you don't use it)")
            continue
        found = True
        if key != key.strip('"\'') or " " in key:
            print(f"  !      {label:20} {name} has quotes or spaces around it: remove them in .env")
            key = key.strip('"\' ')
        status, info = check(name, key)
        mark = "OK  " if status == "OK" else "FAIL"
        print(f"  {mark}   {label:20} {status:10} {info}")
    if not found:
        print("No keys found. Lines in .env must look like  GEMINI_API_KEY=AIza...  (no spaces, no quotes).")
    print("\nNext: python scripts/test_llm.py  (one tiny real call per role; needs model IDs in config/llm.yaml)")


if __name__ == "__main__":
    main()
