"""Configuration loading, deep merging, and validation helpers."""

from __future__ import annotations

import copy
from pathlib import Path
from typing import Any

import yaml


def load_yaml(path: str | Path) -> dict[str, Any]:
    """Load a YAML file into a dictionary."""
    p = Path(path)
    with p.open("r", encoding="utf-8") as f:
        data = yaml.safe_load(f) or {}
    if not isinstance(data, dict):
        raise ValueError(f"Expected YAML mapping in {p}, got {type(data).__name__}")
    return data


def save_yaml(data: dict[str, Any], path: str | Path) -> None:
    """Save a dictionary to a YAML file."""
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    with p.open("w", encoding="utf-8") as f:
        yaml.safe_dump(data, f, sort_keys=False)


def deep_merge(base: dict[str, Any], override: dict[str, Any]) -> dict[str, Any]:
    """Recursively merge override into a copy of base."""
    result = copy.deepcopy(base)
    for k, v in override.items():
        if k in result and isinstance(result[k], dict) and isinstance(v, dict):
            result[k] = deep_merge(result[k], v)
        else:
            result[k] = copy.deepcopy(v)
    return result


def load_config_with_defaults(
    config_path: str | Path,
    default_path: str | Path = "configs/default.yaml",
) -> dict[str, Any]:
    """Load a config file and merge it onto configs/default.yaml if different."""
    cfg_p = Path(config_path)
    def_p = Path(default_path)
    cfg = load_yaml(cfg_p)
    if def_p.exists() and cfg_p.resolve() != def_p.resolve():
        base = load_yaml(def_p)
        return deep_merge(base, cfg)
    return cfg
