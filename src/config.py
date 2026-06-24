"""Config loading + path resolution. Everything is driven by configs/config.yaml."""
from __future__ import annotations

import os
from pathlib import Path
from typing import Any

import yaml

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_CONFIG = PROJECT_ROOT / "configs" / "config.yaml"


class Config:
    def __init__(self, data: dict[str, Any], root: Path = PROJECT_ROOT):
        self._d = data
        self.root = root

    @classmethod
    def load(cls, path: str | os.PathLike | None = None) -> "Config":
        path = Path(path) if path else DEFAULT_CONFIG
        with open(path, "r", encoding="utf-8") as f:
            return cls(yaml.safe_load(f))

    # dict-style access
    def __getitem__(self, key: str) -> Any:
        return self._d[key]

    def get(self, key: str, default: Any = None) -> Any:
        return self._d.get(key, default)

    # --- convenience accessors ---------------------------------------------
    @property
    def classes(self) -> list[str]:
        return list(self._d["classes"])

    @property
    def num_classes(self) -> int:
        return len(self.classes)

    @property
    def input_size(self) -> int:
        return int(self._d["input"]["size"])

    def path(self, key: str) -> Path:
        """Resolve a path from the `paths` block against the project root."""
        return (self.root / self._d["paths"][key]).resolve()

    def ensure_dirs(self) -> None:
        for key in self._d["paths"]:
            self.path(key).mkdir(parents=True, exist_ok=True)
