"""LLM access with a cache, plus a clearly labelled mock for demo mode (REQ-04.9, REQ-08.8).

Real mode: `HTTPChatClient` calls an Anthropic-style Messages API with the key from .env.
It is written from the public request format and has NOT been run in this build (no key, and
the build sandbox blocks most hosts). Test it on one invented scenario before any batch run.

Demo mode: `MockLLM` never calls a network. It is deterministic and is NOT a language model.
"""
from __future__ import annotations

import datetime as dt
import hashlib
import json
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


class HTTPChatClient:  # pragma: no cover - needs a network and a key
    def __init__(self, model: str, api_key: str, url: str = "https://api.anthropic.com/v1/messages",
                 max_tokens: int = 400, temperature: float = 0.0):
        self.model, self.api_key, self.url = model, api_key, url
        self.max_tokens, self.temperature = max_tokens, temperature

    def complete(self, system: str, user: str) -> dict:
        body = json.dumps({"model": self.model, "max_tokens": self.max_tokens, "temperature": self.temperature,
                           "system": system, "messages": [{"role": "user", "content": user}]}).encode("utf-8")
        req = urllib.request.Request(self.url, data=body, headers={
            "content-type": "application/json", "x-api-key": self.api_key, "anthropic-version": "2023-06-01"})
        with urllib.request.urlopen(req, timeout=60) as r:
            out = json.loads(r.read().decode("utf-8"))
        text = "".join(b.get("text", "") for b in out.get("content", []))
        usage = out.get("usage", {})
        return {"text": text, "tokens_in": usage.get("input_tokens"), "tokens_out": usage.get("output_tokens")}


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


def call_json(client, cache: LLMCache, prompt_version: str, model_version: str, system: str, user: str,
              validate, max_tries: int = 3) -> dict:
    """Call with cache; retry invalid JSON up to 3 times, then flag (never drop silently)."""
    k = LLMCache.key(prompt_version, model_version, user)
    hit = cache.get(k)
    if hit is not None:
        return hit
    last = None
    for attempt in range(1, max_tries + 1):
        r = client.complete(system, user)
        last = r["text"]
        try:
            obj = json.loads(r["text"])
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
