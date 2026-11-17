"""Message schema (§7). The same fields in the firmware, simulator and dispatcher."""
from __future__ import annotations

import json
from typing import Any

STATUS_ONLINE = "online"
STATUS_OFFLINE = "offline"

MODES = ("IDLE", "SEARCH", "DEGRADED", "RTB", "CONFIRM")
COMMANDS = ("set_target", "inject_fault", "clear_fault", "set_mode", "return_to_base", "sync_time")

TELEMETRY_FIELDS = ("drone_id", "t", "seq", "gps", "baro", "thermal", "cmd_vel", "mode", "battery_pct")


def make_telemetry(drone_id: str, t: float, seq: int, gps: dict, baro: dict, thermal: dict,
                   cmd_vel: dict, mode: str, battery_pct: float) -> dict[str, Any]:
    return {
        "drone_id": drone_id,
        "t": round(t, 3),
        "seq": seq,
        "gps": gps,
        "baro": baro,
        "thermal": thermal,
        "cmd_vel": cmd_vel,
        "mode": mode,
        "battery_pct": battery_pct,
    }


def make_cmd(cmd: str, **params: Any) -> dict[str, Any]:
    if cmd not in COMMANDS:
        raise ValueError(f"unknown command: {cmd}")
    return {"cmd": cmd, **params}


def validate_telemetry(msg: dict[str, Any]) -> None:
    missing = [k for k in TELEMETRY_FIELDS if k not in msg]
    if missing:
        raise ValueError(f"incomplete telemetry, missing: {missing}")


def encode(msg: dict[str, Any]) -> bytes:
    return json.dumps(msg, separators=(",", ":")).encode("utf-8")


def decode(payload: bytes) -> dict[str, Any]:
    return json.loads(payload.decode("utf-8"))
