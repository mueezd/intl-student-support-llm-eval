"""Offline tests of the four provider clients against recorded-style responses (no network)."""
import io
import json
import urllib.error
import urllib.request

import pytest

from src import llm


class FakeResp(io.BytesIO):
    def __enter__(self): return self
    def __exit__(self, *a): return False


def capture(monkeypatch, payload, errors=0):
    seen, state = [], {"n": 0}
    def fake(req, timeout=60):
        seen.append(req)
        state["n"] += 1
        if state["n"] <= errors:
            raise urllib.error.HTTPError(req.full_url, 429, "rate", {"retry-after": "0"}, io.BytesIO(b"slow down"))
        return FakeResp(json.dumps(payload).encode())
    monkeypatch.setattr(urllib.request, "urlopen", fake)
    monkeypatch.setattr("time.sleep", lambda s: None)
    return seen


def body(req): return json.loads(req.data.decode())


def test_anthropic(monkeypatch):
    seen = capture(monkeypatch, {"content": [{"type": "text", "text": '{"label": "careers"}'}], "usage": {"input_tokens": 5, "output_tokens": 3}})
    r = llm.AnthropicClient("m", "k").complete("sys", "hi")
    b = body(seen[0])
    assert r["text"] == '{"label": "careers"}' and b["system"] == "sys" and b["messages"][0]["content"] == "hi"
    assert seen[0].get_header("X-api-key") == "k"


def test_openai_and_deepseek(monkeypatch):
    seen = capture(monkeypatch, {"choices": [{"message": {"content": "ok"}}], "usage": {"prompt_tokens": 4, "completion_tokens": 1}})
    c = llm.OpenAICompatClient("gpt-x", "k", "https://api.deepseek.com", max_tokens=50, token_param="max_tokens")
    r = c.complete("sys", "hi")
    assert seen[0].full_url == "https://api.deepseek.com/chat/completions" and r["text"] == "ok"
    b = body(seen[0]); assert b["messages"][0] == {"role": "system", "content": "sys"} and b["max_tokens"] == 50
    c2 = llm.OpenAICompatClient("gpt-x", "k", token_param="max_completion_tokens", temperature=None)
    c2.complete("s", "u"); b2 = body(seen[1])
    assert "max_completion_tokens" in b2 and "temperature" not in b2 and seen[1].get_header("Authorization") == "Bearer k"


def test_gemini(monkeypatch):
    seen = capture(monkeypatch, {"candidates": [{"content": {"parts": [{"text": "thinking", "thought": True}, {"text": "answer"}]},
                                                 "finishReason": "STOP"}], "usageMetadata": {"promptTokenCount": 3, "candidatesTokenCount": 1}})
    r = llm.GeminiClient("gemini-x", "k").complete("sys", "hi")
    assert seen[0].full_url.endswith("/models/gemini-x:generateContent") and r["text"] == "answer"
    b = body(seen[0]); assert b["systemInstruction"]["parts"][0]["text"] == "sys" and b["generationConfig"]["maxOutputTokens"] == 400


def test_retry_on_429(monkeypatch):
    seen = capture(monkeypatch, {"choices": [{"message": {"content": "ok"}}]}, errors=2)
    assert llm.OpenAICompatClient("m", "k").complete("s", "u")["text"] == "ok" and len(seen) == 3


def test_make_client_checks():
    cfg = {"models": {"simulator_A": "demo-mock-A", "temperature": 0},
           "llm": {"max_tokens": 300, "roles": {"simulator_A": {"provider": "gemini", "key_env": "GEMINI_API_KEY"}},
                   "providers": {"gemini": {"requests_per_minute": 5}}}}
    with pytest.raises(ValueError, match="no model ID yet"):
        llm.make_client(cfg, {"GEMINI_API_KEY": "k"}, "simulator_A")
    cfg["models"]["simulator_A"] = "gemini-x"
    with pytest.raises(ValueError, match="GEMINI_API_KEY is missing"):
        llm.make_client(cfg, {}, "simulator_A")
    c = llm.make_client(cfg, {"GEMINI_API_KEY": "k"}, "simulator_A")
    assert isinstance(c, llm.GeminiClient) and c.min_interval == 12.0 and c.max_tokens == 300


def test_llm_yaml_merge_and_checks(tmp_path):
    import shutil
    from src.config import check_llm_settings, load_config, project_root
    root = project_root()
    (tmp_path / "config").mkdir()
    shutil.copy(root / "config/config.yaml", tmp_path / "config/config.yaml")
    import re
    text = (root / "config/llm.yaml").read_text(encoding="utf-8")
    text = re.sub(r'(\n    model: )"[^"]*"', r'\1""', text)          # start from a blank template
    text = re.sub(r'(\n    chosen_on: )"[^"]*"', r'\1""', text)
    (tmp_path / "config/llm.yaml").write_text(text, encoding="utf-8")
    cfg = load_config(tmp_path, apply_models=True)
    assert cfg["llm"]["roles"]["simulator_A"]["provider"] == "gemini" and cfg["models"]["simulator_A"].startswith("demo-")
    assert any("no model ID" in p for p in check_llm_settings(cfg, {}))
    filled = text.replace('provider: deepseek', 'provider: gemini').replace('model: ""', 'model: "m-1"', 1)
    (tmp_path / "config/llm.yaml").write_text(filled, encoding="utf-8")
    cfg = load_config(tmp_path, apply_models=True)
    probs = check_llm_settings(cfg, {"GEMINI_API_KEY": "k"})
    assert cfg["models"]["simulator_A"] == "m-1"
    assert any("different families" in p for p in probs) and any("chosen_on" in p for p in probs)
    assert load_config(tmp_path, apply_models=False)["models"]["simulator_A"].startswith("demo-")


def test_kimi_uses_moonshot_base(monkeypatch):
    seen = capture(monkeypatch, {"choices": [{"message": {"content": "ok"}}]})
    cfg = {"models": {"simulator_B": "kimi-x", "temperature": 0},
           "llm": {"roles": {"simulator_B": {"provider": "kimi", "key_env": "KIMI_API_KEY"}}, "providers": {}}}
    c = llm.make_client(cfg, {"KIMI_API_KEY": "k"}, "simulator_B")
    assert c.complete("s", "u")["text"] == "ok" and seen[0].full_url == "https://api.moonshot.ai/v1/chat/completions"


def test_parse_json_reply_and_cache_key(tmp_path):
    assert llm.parse_json_reply('```json\n{"label": "careers"}\n```') == {"label": "careers"}
    assert llm.parse_json_reply('Here you go: {"a": 1} hope that helps') == {"a": 1}
    assert llm.parse_json_reply('{\u201cR1\u201d: 1}') == {"R1": 1}

    class C:
        n = 0
        def complete(self, s, u):
            C.n += 1
            return {"text": '{"ok": true}'}
    cache = llm.LLMCache(tmp_path / "c.jsonl")
    llm.call_json(C(), cache, "p1", "m", "system A", "same input", lambda o: True)
    llm.call_json(C(), cache, "p1", "m", "system B", "same input", lambda o: True)
    llm.call_json(C(), cache, "p1", "m", "system A", "same input", lambda o: True)
    assert C.n == 2   # different system prompt = new call; same prompt = cached


def test_dry_run_client_and_make_client():
    import json as _j
    c = llm.make_client({"models": {"evaluator": "demo-mock"}, "llm": {"dry_run": True, "roles": {}}}, {}, "evaluator")
    assert isinstance(c, llm.DryRunClient)                      # no key and no model ID needed
    out = _j.loads(c.complete('Answer only with JSON:\n{"R3": {"answer": "yes|no|cannot_tell"}, "R4": {}}', "{}")["text"])
    assert out["R3"]["answer"] == "cannot_tell" and "R4" in out
    r = c.complete("personal_tutor: deadlines\nstudent_support: money, housing, landlords\n" + 'Answer only with JSON, exactly: {"label": "x"}', "my landlord")
    assert _j.loads(r["text"])["label"] == "student_support"


def test_read_prompt_wordings(tmp_path):
    from src import agents
    d = tmp_path / "materials/prompts"; d.mkdir(parents=True)
    (d / "role_judge-v1.txt").write_text("# note\nA text")
    (d / "role_judge-v1-B.txt").write_text("B text")
    (d / "role_judge-v2.txt").write_text("A2 text")
    assert agents.read_prompt(tmp_path, "role_judge") == ("A2 text", "role_judge-v2")
    assert agents.read_prompt(tmp_path, "role_judge", "B") == ("B text", "role_judge-v1-B")
    with pytest.raises(FileNotFoundError):
        agents.read_prompt(tmp_path, "role_judge", "C")


def test_extra_body_merged(monkeypatch):
    seen = capture(monkeypatch, {"candidates": [{"content": {"parts": [{"text": "ok"}]}}]})
    cfg = {"models": {"simulator_A": "gemini-x", "temperature": 0},
           "llm": {"roles": {"simulator_A": {"provider": "gemini", "key_env": "K"}},
                   "providers": {"gemini": {"send_temperature": False,
                                            "extra_body": {"generationConfig": {"thinkingConfig": {"thinkingLevel": "low"}}}}}}}
    llm.make_client(cfg, {"K": "k"}, "simulator_A").complete("s", "u")
    g = body(seen[0])["generationConfig"]
    assert g["thinkingConfig"] == {"thinkingLevel": "low"} and "maxOutputTokens" in g and "temperature" not in g
    seen2 = capture(monkeypatch, {"choices": [{"message": {"content": "ok"}}]})
    cfg["llm"]["roles"]["simulator_B"] = {"provider": "deepseek", "key_env": "K"}
    cfg["models"]["simulator_B"] = "deepseek-flash"
    cfg["llm"]["providers"]["deepseek"] = {"extra_body": {"thinking": {"type": "disabled"}}}
    llm.make_client(cfg, {"K": "k"}, "simulator_B").complete("s", "u")
    assert body(seen2[0])["thinking"] == {"type": "disabled"} and body(seen2[0])["temperature"] == 0


def test_timeout_is_retried(monkeypatch):
    import io, urllib.request
    calls = {"n": 0}

    class Resp(io.BytesIO):
        def __enter__(self): return self
        def __exit__(self, *a): pass

    def fake(req, timeout=None):
        calls["n"] += 1
        if calls["n"] == 1:
            raise TimeoutError("The read operation timed out")
        return Resp(b'{"choices": [{"message": {"content": "ok"}}]}')
    monkeypatch.setattr(urllib.request, "urlopen", fake)
    monkeypatch.setattr("time.sleep", lambda s: None)
    c = llm.OpenAICompatClient("m", "k")
    assert c.complete("s", "u")["text"] == "ok" and calls["n"] == 2


def _http_error(code, body):
    import io, urllib.error
    return urllib.error.HTTPError("u", code, "x", {}, io.BytesIO(body.encode()))


def test_daily_quota_stops_at_once(monkeypatch):
    import urllib.request
    calls = {"n": 0}

    def fake(req, timeout=None):
        calls["n"] += 1
        raise _http_error(429, '{"error": {"details": [{"violations": [{"quotaId": "GenerateRequestsPerDayPerProjectPerModel-FreeTier"}]}]}}')
    monkeypatch.setattr(urllib.request, "urlopen", fake)
    monkeypatch.setattr("time.sleep", lambda s: None)
    import pytest
    with pytest.raises(RuntimeError, match="DAILY QUOTA"):
        llm.OpenAICompatClient("m", "k").complete("s", "u")
    assert calls["n"] == 1


def test_retry_delay_from_body(monkeypatch):
    import io, urllib.request
    calls, waits = {"n": 0}, []

    class Resp(io.BytesIO):
        def __enter__(self): return self
        def __exit__(self, *a): pass

    def fake(req, timeout=None):
        calls["n"] += 1
        if calls["n"] == 1:
            raise _http_error(429, '{"error": {"details": [{"retryDelay": "37s"}]}}')
        return Resp(b'{"choices": [{"message": {"content": "ok"}}]}')
    monkeypatch.setattr(urllib.request, "urlopen", fake)
    monkeypatch.setattr("time.sleep", lambda s: waits.append(s))
    assert llm.OpenAICompatClient("m", "k").complete("s", "u")["text"] == "ok" and 38.0 in waits
