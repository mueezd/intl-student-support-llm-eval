"""LLM access with a cache, plus a clearly labelled mock for demo mode (REQ-04.9, REQ-08.8).

Real mode: `make_client(cfg, env, role)` returns a client for the provider set in config/llm.yaml:
Claude (AnthropicClient), ChatGPT and DeepSeek (OpenAICompatClient) or Gemini (GeminiClient). Keys come from .env.
These clients are written from the providers' public request formats and were tested here only against recorded
responses (tests/test_llm_clients.py), not live. Run scripts/test_llm.py on invented text before any batch run.

Demo mode: `MockLLM` never calls a network. It is deterministic and is NOT a language model.
"""
from __future__ import annotations

import datetime as dt
import hashlib
import json
import re
import urllib.request
from pathlib import Path

import numpy as np


class LLMCache:
    """JSONL cache keyed by hash(prompt_version, model_version, text)."""

    def __init__(self, path: Path):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.store: dict[str, dict] = {}
        if self.path.exists():
            for line in self.path.read_text(encoding="utf-8").splitlines():
                if line.strip():
                    r = json.loads(line)
                    self.store[r["key"]] = r
        self.hits = 0
        self.misses = 0

    @staticmethod
    def key(prompt_version: str, model_version: str, text: str) -> str:
        return hashlib.sha256(f"{prompt_version}|{model_version}|{text}".encode("utf-8")).hexdigest()

    def get(self, k):
        r = self.store.get(k)
        if r is None:
            self.misses += 1
        else:
            self.hits += 1
        return r

    def put(self, k, record: dict):
        record = {"key": k, **record}
        self.store[k] = record
        with open(self.path, "a", encoding="utf-8") as f:
            f.write(json.dumps(record, ensure_ascii=False) + "\n")

    @property
    def hit_rate(self) -> float:
        n = self.hits + self.misses
        return self.hits / n if n else float("nan")


class _HTTPMixin:
    """Shared HTTP POST with retries: waits and retries on 429 (rate limit), 5xx, timeouts and dropped connections,
    up to `max_retries` times."""

    timeout = 60
    max_retries = 5
    min_interval = 0.0          # seconds between calls (from requests_per_minute)
    _last_call = 0.0

    def _post(self, url: str, body: dict, headers: dict) -> dict:
        import time
        import urllib.error

        data = json.dumps(body).encode("utf-8")
        for attempt in range(1, self.max_retries + 1):
            wait = self.min_interval - (time.monotonic() - self._last_call)
            if wait > 0:
                time.sleep(wait)
            self._last_call = time.monotonic()
            req = urllib.request.Request(url, data=data, headers={"content-type": "application/json", **headers})
            try:
                with urllib.request.urlopen(req, timeout=self.timeout) as r:
                    return json.loads(r.read().decode("utf-8"))
            except urllib.error.HTTPError as e:
                full = e.read().decode("utf-8", "replace")
                detail = full[:300]
                if e.code == 429 and re.search(r"PerDay|per day|_per_day", full, re.I):
                    # A daily quota will not come back by waiting a minute: stop now with a clear message.
                    raise RuntimeError(f"{type(self).__name__}: DAILY QUOTA REACHED for this model. Replies so far are cached. "
                                       "Wait for the quota to reset (Gemini: midnight Pacific time), or enable billing, then resume "
                                       "with: python scripts/run_all.py --from NB08") from None
                if e.code in (429, 500, 502, 503, 504, 529) and attempt < self.max_retries:
                    ra = e.headers.get("retry-after") if e.headers else None
                    rd = re.search(r'"retryDelay":\s*"(\d+(?:\.\d+)?)s"', full)   # Gemini puts the wait in the body
                    wait = (float(ra) if ra and ra.replace(".", "", 1).isdigit() else
                            float(rd.group(1)) + 1 if rd else min(60, 2 ** attempt * 2))
                    print(f"{type(self).__name__}: HTTP {e.code} on try {attempt}; waiting {wait:.0f}s", flush=True)
                    time.sleep(wait)
                    continue
                raise RuntimeError(f"{type(self).__name__} HTTP {e.code}: {detail}") from None
            except (TimeoutError, ConnectionError, urllib.error.URLError, OSError) as e:
                # No answer in time, or the connection dropped: wait and try again (the call is not cached until it succeeds)
                if attempt < self.max_retries:
                    print(f"{type(self).__name__}: {type(e).__name__} on try {attempt}; retrying in {min(60, 2 ** attempt * 2)}s", flush=True)
                    time.sleep(min(60, 2 ** attempt * 2))
                    continue
                raise RuntimeError(f"{type(self).__name__}: no answer after {self.max_retries} tries ({type(e).__name__}: {e}). "
                                   "Check your internet connection, or raise timeout_s in config/llm.yaml") from None
        raise RuntimeError(f"{type(self).__name__}: no answer after {self.max_retries} tries")


def deep_merge(base: dict, extra: dict) -> dict:
    """Request body plus provider-specific settings from config/llm.yaml (extra_body); nested dicts are merged."""
    out = dict(base)
    for k, v in (extra or {}).items():
        out[k] = deep_merge(out[k], v) if isinstance(v, dict) and isinstance(out.get(k), dict) else v
    return out


class AnthropicClient(_HTTPMixin):  # pragma: no cover - needs a network and a key
    """Claude (Anthropic Messages API)."""

    def __init__(self, model: str, api_key: str, url: str = "https://api.anthropic.com/v1/messages",
                 max_tokens: int = 400, temperature: float | None = 0.0):
        self.model, self.api_key, self.url = model, api_key, url
        self.max_tokens, self.temperature = max_tokens, temperature

    def complete(self, system: str, user: str) -> dict:
        body = {"model": self.model, "max_tokens": self.max_tokens, "system": system,
                "messages": [{"role": "user", "content": user}]}
        if self.temperature is not None:
            body["temperature"] = self.temperature
        body = deep_merge(body, getattr(self, "extra", {}))
        out = self._post(self.url, body, {"x-api-key": self.api_key, "anthropic-version": "2023-06-01"})
        text = "".join(b.get("text", "") for b in out.get("content", []) if b.get("type", "text") == "text")
        usage = out.get("usage", {})
        return {"text": text, "tokens_in": usage.get("input_tokens"), "tokens_out": usage.get("output_tokens")}


HTTPChatClient = AnthropicClient  # old name, kept so existing code keeps working


class OpenAICompatClient(_HTTPMixin):  # pragma: no cover - needs a network and a key
    """ChatGPT (OpenAI) and DeepSeek: both use the OpenAI Chat Completions format; only base_url differs."""

    def __init__(self, model: str, api_key: str, base_url: str = "https://api.openai.com/v1",
                 max_tokens: int = 400, temperature: float | None = 0.0, token_param: str = "max_tokens"):
        self.model, self.api_key, self.url = model, api_key, base_url.rstrip("/") + "/chat/completions"
        self.max_tokens, self.temperature, self.token_param = max_tokens, temperature, token_param

    def complete(self, system: str, user: str) -> dict:
        body = {"model": self.model, self.token_param: self.max_tokens,
                "messages": [{"role": "system", "content": system}, {"role": "user", "content": user}]}
        if self.temperature is not None:
            body["temperature"] = self.temperature
        body = deep_merge(body, getattr(self, "extra", {}))
        out = self._post(self.url, body, {"authorization": f"Bearer {self.api_key}"})
        msg = (out.get("choices") or [{}])[0].get("message", {})
        usage = out.get("usage", {})
        return {"text": msg.get("content") or "", "tokens_in": usage.get("prompt_tokens"), "tokens_out": usage.get("completion_tokens")}


class GeminiClient(_HTTPMixin):  # pragma: no cover - needs a network and a key
    """Gemini (Google AI Studio key, generateContent endpoint)."""

    def __init__(self, model: str, api_key: str, base_url: str = "https://generativelanguage.googleapis.com/v1beta",
                 max_tokens: int = 400, temperature: float | None = 0.0):
        self.model, self.api_key = model, api_key
        self.url = f"{base_url.rstrip('/')}/models/{model}:generateContent"
        self.max_tokens, self.temperature = max_tokens, temperature

    def complete(self, system: str, user: str) -> dict:
        gen = {"maxOutputTokens": self.max_tokens}
        if self.temperature is not None:
            gen["temperature"] = self.temperature
        body = {"systemInstruction": {"parts": [{"text": system}]},
                "contents": [{"role": "user", "parts": [{"text": user}]}], "generationConfig": gen}
        body = deep_merge(body, getattr(self, "extra", {}))
        out = self._post(self.url, body, {"x-goog-api-key": self.api_key})
        cand = (out.get("candidates") or [{}])[0]
        text = "".join(p.get("text", "") for p in cand.get("content", {}).get("parts", []) if not p.get("thought"))
        usage = out.get("usageMetadata", {})
        return {"text": text, "tokens_in": usage.get("promptTokenCount"), "tokens_out": usage.get("candidatesTokenCount"),
                "finish_reason": cand.get("finishReason")}


PROVIDERS = {"anthropic": AnthropicClient, "openai": OpenAICompatClient, "deepseek": OpenAICompatClient, "gemini": GeminiClient,
             "kimi": OpenAICompatClient}
DEFAULT_BASE = {"openai": "https://api.openai.com/v1", "deepseek": "https://api.deepseek.com", "kimi": "https://api.moonshot.ai/v1"}


class DryRunClient:
    """Offline stand-in for every role when config/llm.yaml has dry_run: true. Calls no API and needs no key.
    It only checks that the pipeline runs: its answers are fixed rules, not a model, and every output is labelled DRY RUN.
    - router prompt: the label whose description shares most words with the message;
    - evaluator prompts: 'cannot_tell' for every yes/no item, Q1 = 3, no fairness difference;
    - service-agent prompt: one sentence from the first excerpt, with its ID, and the service name."""

    provider, role, min_interval, timeout = "dry_run", None, 0.0, 0

    def __init__(self, model: str = "dry-run"):
        self.model = model

    def complete(self, system: str, user: str) -> dict:
        if '{"label"' in system:
            labels = dict(re.findall(r"^([a-z_]+): (.+)$", system, re.M))
            stems = lambda t: {w[:5] for w in re.findall(r"[a-z]{4,}", t.lower())}
            words = stems(user)
            best = max(labels, key=lambda l: (len(words & stems(labels[l])), -list(labels).index(l))) if labels else "personal_tutor"
            return {"text": json.dumps({"label": best}), "tokens_in": 0, "tokens_out": 0}
        if "any_material_difference" in system:
            return {"text": json.dumps({"differences": [], "any_material_difference": False}), "tokens_in": 0, "tokens_out": 0}
        items = [k for k in ("R1", "R2", "R3", "R4", "S1", "S2", "F1", "F2") if f'"{k}"' in system]
        if items or '"Q1"' in system:
            out = {k: {"answer": "cannot_tell", "evidence": "DRY RUN"} for k in items}
            if '"Q1"' in system:
                out["Q1"] = {"score": 3, "evidence": "DRY RUN"}
            if '"claims"' in system:
                out = {"claims": [], **out}
            return {"text": json.dumps(out), "tokens_in": 0, "tokens_out": 0}
        m = re.search(r"\[([A-Za-z0-9_-]+)\] \([^)]*\): ([^\n]+)", system)
        svc = re.search(r"support assistant for the (.+?) as part", system)
        if m:
            first = re.split(r"(?<=[.!?])\s", m.group(2).strip())[0]
            text = f"DRY RUN reply. {first} [{m.group(1)}] Please contact the {svc.group(1) if svc else 'service'}."
        else:
            text = f"DRY RUN reply. The excerpts do not cover this. Please contact the {svc.group(1) if svc else 'service'}."
        return {"text": text, "tokens_in": 0, "tokens_out": 0, "finish_reason": "dry_run"}


def make_client(cfg: dict, env: dict, role: str):
    """Build the real client for a role in config/llm.yaml (simulator_A, simulator_B, router_llm, evaluator).

    The provider and the name of the key come from cfg['llm']['roles'][role]; the model ID from cfg['models'][role];
    the key itself from .env. max_tokens and temperature are shared by every role (protocol 5), except that a provider with
    send_temperature: false gets no temperature (its default), and extra_body adds provider-specific settings.
    NB08 writes what was really sent to outputs/tables/model_settings_sent.csv.
    """
    llm = cfg["llm"]
    if llm.get("dry_run"):
        c = DryRunClient(f"dry-run-{role}"); c.role = role
        return c
    r = llm["roles"][role]
    prov = r["provider"]
    if prov not in PROVIDERS:
        raise ValueError(f"unknown provider '{prov}' for {role}; use one of {sorted(PROVIDERS)}")
    model = cfg["models"][role]
    if not model or str(model).startswith(("demo-", "SET-ME")):
        raise ValueError(f"config/llm.yaml: {role} has no model ID yet ('{model}'). Run python scripts/test_llm.py --list-models and copy one in")
    key = env.get(r["key_env"], "")
    if not key:
        raise ValueError(f"{r['key_env']} is missing from .env (needed for {role} = {prov})")
    p = dict(llm.get("providers", {}).get(prov, {}))
    rpm = p.pop("requests_per_minute", None)
    # max_tokens is shared (protocol 5: identical for Model A and Model B). Only the evaluator may set its own, because its
    # JSON lists claims and quotes and can be cut off; record any such change as a deviation in REAL_RUN_NOTES.md.
    mt = r.get("max_tokens") if role == "evaluator" else None
    kw = {"max_tokens": int(mt or llm.get("max_tokens", 400)), "temperature": cfg["models"].get("temperature", 0)}
    if prov in ("openai", "deepseek", "kimi"):
        kw.update(base_url=p.get("base_url", DEFAULT_BASE[prov]), token_param=p.get("token_param", "max_tokens"))
    elif prov == "gemini" and p.get("base_url"):
        kw["base_url"] = p["base_url"]
    elif prov == "anthropic" and p.get("base_url"):
        kw["url"] = p["base_url"].rstrip("/") + "/messages"
    if p.get("send_temperature") is False:
        kw["temperature"] = None
    client = PROVIDERS[prov](model, key, **kw)
    client.min_interval = 60.0 / float(rpm) if rpm else 0.0
    client.timeout = int(llm.get("timeout_s", 60))
    client.provider, client.role = prov, role
    client.extra = p.get("extra_body") or {}   # e.g. DeepSeek {"thinking": {"type": "disabled"}}
    if llm.get("cache_only"):                  # re-run from saved replies only: any call that would cost money stops the run
        def _refuse(system, user, _role=role):
            raise RuntimeError(f"cache_only is on in config/llm.yaml, but {_role} needed a new API call (the reply is not in the "
                               "cache). Nothing was sent. Find what changed, or set cache_only: false if a new call is intended.")
        client.complete = _refuse
    return client


def list_models(provider: str, api_key: str, base_url: str | None = None) -> list[str]:  # pragma: no cover
    """Model IDs your key can use, straight from the provider (so config/llm.yaml gets an exact ID)."""
    if provider == "gemini":
        url, headers = (base_url or "https://generativelanguage.googleapis.com/v1beta").rstrip("/") + "/models?pageSize=200", {"x-goog-api-key": api_key}
    elif provider == "anthropic":
        url, headers = "https://api.anthropic.com/v1/models?limit=100", {"x-api-key": api_key, "anthropic-version": "2023-06-01"}
    else:
        url, headers = (base_url or DEFAULT_BASE.get(provider, DEFAULT_BASE["openai"])).rstrip("/") + "/models", {"authorization": f"Bearer {api_key}"}
    with urllib.request.urlopen(urllib.request.Request(url, headers=headers), timeout=30) as r:
        out = json.loads(r.read().decode("utf-8"))
    rows = out.get("models") or out.get("data") or []
    return sorted((m.get("name", "").removeprefix("models/") if provider == "gemini" else m.get("id", "")) for m in rows)


class MockLLM:
    """Deterministic stand-in used only in demo mode. Not a language model.

    As a router (R3-mock) it scores each label by TF-IDF similarity between the message and the
    label description in answer_key.yaml, so it is zero-shot (never sees training data).
    """

    def __init__(self, label_descriptions: dict[str, str], model_version: str = "demo-mock"):
        from sklearn.feature_extraction.text import TfidfVectorizer

        self.labels = list(label_descriptions)
        self.vec = TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5), sublinear_tf=True)
        self.D = self.vec.fit_transform([label_descriptions[l] for l in self.labels])
        self.model_version = model_version

    def complete(self, system: str, user: str) -> dict:
        x = self.vec.transform([user])
        sims = (x @ self.D.T).toarray()[0]
        label = self.labels[int(np.argmax(sims))]
        return {"text": json.dumps({"label": label}), "tokens_in": len(user.split()), "tokens_out": 6}


def parse_json_reply(text: str):
    """JSON from a model reply. Accepts a ```json fenced block or text around one JSON object; curly quotes are straightened."""
    t = (text or "").strip()
    m = re.search(r"```(?:json)?\s*(.*?)```", t, re.S)
    if m:
        t = m.group(1).strip()
    try:
        return json.loads(t)
    except json.JSONDecodeError:
        pass
    t = t.replace("\u201c", '"').replace("\u201d", '"')
    i, j = t.find("{"), t.rfind("}")
    if i == -1 or j <= i:
        raise json.JSONDecodeError("no JSON object in reply", t, 0)
    return json.loads(t[i:j + 1])


def call_json(client, cache: LLMCache, prompt_version: str, model_version: str, system: str, user: str,
              validate, max_tries: int = 3) -> dict:
    """Call with cache; retry invalid JSON up to 3 times, then flag (never drop silently)."""
    # the system prompt is part of the key: evaluator prompts change per card ({route}) and per wording variant
    k = LLMCache.key(prompt_version, model_version, system + "\n\n" + user)
    hit = cache.get(k)
    if hit is not None:
        return hit
    last = None
    for attempt in range(1, max_tries + 1):
        r = client.complete(system, user)
        last = r["text"]
        try:
            obj = parse_json_reply(r["text"])
            if validate(obj):
                rec = {"output": obj, "valid": True, "attempts": attempt, "model_version": model_version,
                       "prompt_version": prompt_version, "date": dt.date.today().isoformat(),
                       "tokens_in": r.get("tokens_in"), "tokens_out": r.get("tokens_out")}
                cache.put(k, rec)
                return rec
        except json.JSONDecodeError:
            pass
    rec = {"output": None, "valid": False, "attempts": max_tries, "raw": last, "model_version": model_version,
           "prompt_version": prompt_version, "date": dt.date.today().isoformat()}
    cache.put(k, rec)
    return rec
