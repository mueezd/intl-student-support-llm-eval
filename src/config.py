"""Load settings, fix seeds and find the project root (REQ-G2, REQ-G3)."""
from __future__ import annotations

import os
import random
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import yaml


def project_root() -> Path:
    """Walk up from the current folder until config/config.yaml is found."""
    here = Path.cwd().resolve()
    for p in [here, *here.parents]:
        if (p / "config" / "config.yaml").exists():
            return p
    raise FileNotFoundError("config/config.yaml not found above " + str(here))


def load_yaml(path: Path | str) -> Any:
    with open(path, encoding="utf-8") as f:
        return yaml.safe_load(f)


def load_env(root: Path) -> dict:
    """Read .env (KEY=VALUE lines) without printing values."""
    env = {}
    p = root / ".env"
    if p.exists():
        for line in p.read_text(encoding="utf-8").splitlines():
            line = line.strip()
            if line and not line.startswith("#") and "=" in line:
                k, v = line.split("=", 1)
                env[k.strip()] = v.split(" #", 1)[0].strip().strip('"\'').strip()  # ignore an inline comment and quotes
    for k in os.environ:
        if k.endswith("_API_KEY"):
            env.setdefault(k, os.environ[k])
    return env


@dataclass
class Settings:
    root: Path
    cfg: dict
    key: dict
    env: dict

    @property
    def demo(self) -> bool:
        return self.cfg["mode"] == "demo"

    @property
    def provisional(self) -> bool:
        """Real mode run before every sign-off exists: checks warn instead of stopping; outputs are labelled."""
        return (not self.demo) and bool(self.cfg.get("provisional", False))

    @property
    def dry_run(self) -> bool:
        return (not self.demo) and bool((self.cfg.get("llm") or {}).get("dry_run", False))

    @property
    def watermark(self) -> str | None:
        if self.demo:
            return "DEMO: synthetic data, not results"
        parts = (["PROVISIONAL: unchecked materials"] if self.provisional else []) + (["DRY RUN: stand-in model"] if self.dry_run else [])
        return (" + ".join(parts) + ", not final results") if parts else None

    @property
    def seed(self) -> int:
        return int(self.cfg["seed"])

    def path(self, name: str) -> Path:
        p = self.root / self.cfg["paths"][name]
        return p

    def setting(self, section: str, name: str):
        """Read a setting, applying demo_overrides when mode is demo."""
        if self.demo and name in (self.cfg.get("demo_overrides") or {}):
            return self.cfg["demo_overrides"][name]
        return self.cfg[section][name]


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    try:  # torch is optional
        import torch  # type: ignore

        torch.manual_seed(seed)
    except Exception:
        pass


LLM_ROLES = ("simulator_A", "simulator_B", "router_llm", "evaluator")
PROVIDERS = ("gemini", "deepseek", "openai", "anthropic", "kimi")


def load_config(root: Path, apply_models: bool | None = None) -> dict:
    """config/config.yaml plus the hand-edited LLM settings in config/llm.yaml (if present).
    In real mode (or apply_models=True) a filled-in llm.yaml model replaces the demo value in config.yaml models;
    in demo mode the mock IDs are kept, so demo outputs never carry a real model's name."""
    cfg = load_yaml(root / "config" / "config.yaml")
    if apply_models is None:
        apply_models = cfg.get("mode") == "real"   # (a dry run needs no model IDs)
    f = root / "config" / "llm.yaml"
    if f.exists():
        llm = load_yaml(f) or {}
        roles = llm.get("roles") or {}
        cfg["llm"] = {"max_tokens": llm.get("max_tokens", 600), "timeout_s": llm.get("timeout_s", 60), "dry_run": bool(llm.get("dry_run", False)),
                      "providers": llm.get("providers") or {},
                      "roles": {r: {"provider": str(v.get("provider", "")).strip().lower(), "key_env": str(v.get("key_env", "")).strip(),
                                    "chosen_on": v.get("chosen_on", "")} for r, v in roles.items()}}
        for r, v in roles.items():
            m = str(v.get("model") or "").strip()
            if m and apply_models:
                cfg["models"][r] = m
    return cfg


def check_llm_settings(cfg: dict, env: dict | None = None) -> list[str]:
    """Plain-language problems with the LLM settings (empty list = fine)."""
    out = []
    roles = (cfg.get("llm") or {}).get("roles") or {}
    for r in LLM_ROLES:
        v = roles.get(r)
        if not v:
            out.append(f"llm.yaml: role {r} is missing"); continue
        if v["provider"] not in PROVIDERS:
            out.append(f"llm.yaml: {r} provider '{v['provider']}' must be one of {', '.join(PROVIDERS)}")
        m = str(cfg["models"].get(r, ""))
        if not m or m.startswith(("demo-", "SET-ME")):
            out.append(f"llm.yaml: {r} has no model ID yet (run python scripts/test_llm.py --list-models)")
        elif not v.get("chosen_on"):
            out.append(f"llm.yaml: {r} model is set but chosen_on (the date) is empty")
        if env is not None and v.get("key_env") and not env.get(v["key_env"]):
            out.append(f".env: {v['key_env']} (needed by {r}) is empty")
    pa, pb, pe = (roles.get(r, {}).get("provider") for r in ("simulator_A", "simulator_B", "evaluator"))
    if pa and pa == pb:
        out.append(f"Protocol: simulator_A and simulator_B are both '{pa}'; they must be different families")
    if pe and pe in (pa, pb):
        out.append(f"Protocol: evaluator uses '{pe}', the same family as Model A or B; it must be a third family")
    return out


def load_settings() -> Settings:
    root = project_root()
    cfg = load_config(root)
    key = load_yaml(root / "config" / "answer_key.yaml")
    env = load_env(root)
    set_seed(int(cfg["seed"]))
    return Settings(root=root, cfg=cfg, key=key, env=env)
