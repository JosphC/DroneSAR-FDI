"""Loading config.yaml (§10)."""
from __future__ import annotations

import logging
import sys
from pathlib import Path
from typing import Any

import yaml

DEFAULT_CONFIG_PATH = Path(__file__).resolve().parent.parent / "config.yaml"


def load_config(path: str | Path | None = None) -> dict[str, Any]:
    with open(path or DEFAULT_CONFIG_PATH, encoding="utf-8") as f:
        return yaml.safe_load(f)


def mqtt_prefix(cfg: dict[str, Any]) -> str:
    m = cfg["mqtt"]
    return f"{m['prefix_root']}/{m['team']}"


def utf8_console() -> None:
    """The Windows console defaults to cp1252; force UTF-8 for diacritics."""
    for stream in (sys.stdout, sys.stderr):
        if hasattr(stream, "reconfigure"):
            stream.reconfigure(encoding="utf-8")


def setup_logging(cfg: dict[str, Any]) -> None:
    utf8_console()
    logging.basicConfig(level=cfg["logging"]["level"], format="%(asctime)s %(name)s %(message)s")
