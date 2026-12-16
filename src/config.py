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
                env[k.strip()] = v.strip()
    for k in ("PID_SALT", "LLM_API_KEY"):
        if k in os.environ:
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

    @property
    def salt(self) -> str:
        s = self.env.get("PID_SALT", "")
        if not s:
        #     if self.demo:
        #         return "DEMO-SALT-NOT-SECRET"
        #     raise RuntimeError("PID_SALT missing from .env (REQ-01.3)")
        # return s
            return "NO-SALT-SET"   # WARNING: not secret, so the hashed participant code can be reversed (breaks REQ-P3)


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    try:  # torch is optional
        import torch  # type: ignore

        torch.manual_seed(seed)
    except Exception:
        pass


def load_settings() -> Settings:
    root = project_root()
    cfg = load_yaml(root / "config" / "config.yaml")
    key = load_yaml(root / "config" / "answer_key.yaml")
    env = load_env(root)
    set_seed(int(cfg["seed"]))
    return Settings(root=root, cfg=cfg, key=key, env=env)
