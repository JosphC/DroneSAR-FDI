"""Logging (§3.3): JSONL for everything entering/leaving the dispatcher, plus a flat CSV for telemetry.

Layout:  <logging.dir>/<run_id>/telemetry.jsonl | telemetry.csv | events.jsonl
Later stages add new streams (residuals, FDI decisions) via `log(stream, record)`.
"""
from __future__ import annotations

import csv
import json
import threading
import time
from pathlib import Path
from typing import Any, IO

TELEMETRY_CSV_COLUMNS = (
    "rx_wall", "drone_id", "t", "seq",
    "gps.x", "gps.y", "gps.alt_m", "gps.hdop", "gps.sats",
    "baro.pressure_hpa", "baro.alt_m",
    "thermal.t_max", "thermal.t_mean",
    "cmd_vel.vx", "cmd_vel.vy", "cmd_vel.vz",
    "mode", "battery_pct",
)


def flatten(d: dict[str, Any], prefix: str = "") -> dict[str, Any]:
    out: dict[str, Any] = {}
    for k, v in d.items():
        key = f"{prefix}{k}"
        if isinstance(v, dict):
            out.update(flatten(v, key + "."))
        else:
            out[key] = v
    return out


class RunLogger:
    def __init__(self, cfg: dict[str, Any], run_id: str | None = None, base_dir: str | Path | None = None,
                 streams: set[str] | None = None):
        """`streams`: if given, only these streams are written (e.g. experiments omit telemetry)."""
        self.run_id = run_id or time.strftime("%Y%m%d-%H%M%S")
        self.streams = streams
        self.dir = Path(base_dir or cfg["logging"]["dir"]) / self.run_id
        self.dir.mkdir(parents=True, exist_ok=True)
        self._files: dict[str, IO[str]] = {}
        self._lock = threading.Lock()
        self._csv_writer = None
        if cfg["logging"]["csv"] and (streams is None or "telemetry" in streams):
            self._csv_file = open(self.dir / "telemetry.csv", "w", newline="", encoding="utf-8")
            self._csv_writer = csv.DictWriter(self._csv_file, fieldnames=TELEMETRY_CSV_COLUMNS,
                                              extrasaction="ignore")
            self._csv_writer.writeheader()

    def _stream(self, name: str) -> IO[str]:
        f = self._files.get(name)
        if f is None:
            f = open(self.dir / f"{name}.jsonl", "a", encoding="utf-8")
            self._files[name] = f
        return f

    def log(self, stream: str, record: dict[str, Any]) -> None:
        if self.streams is not None and stream not in self.streams:
            return
        line = json.dumps(record, separators=(",", ":"), ensure_ascii=False)
        with self._lock:
            self._stream(stream).write(line + "\n")

    def log_telemetry(self, msg: dict[str, Any], rx_wall: float) -> None:
        self.log("telemetry", {"rx_wall": rx_wall, **msg})
        if self._csv_writer is not None:
            row = {"rx_wall": rx_wall, **flatten(msg)}
            with self._lock:
                self._csv_writer.writerow(row)

    def log_event(self, kind: str, t: float | None, **data: Any) -> None:
        self.log("events", {"kind": kind, "t": t, "wall": time.time(), **data})

    def flush(self) -> None:
        with self._lock:
            for f in self._files.values():
                f.flush()
            if self._csv_writer is not None:
                self._csv_file.flush()

    def close(self) -> None:
        with self._lock:
            for f in self._files.values():
                f.close()
            self._files.clear()
            if self._csv_writer is not None:
                self._csv_file.close()
                self._csv_writer = None

    def __enter__(self) -> "RunLogger":
        return self

    def __exit__(self, *exc) -> None:
        self.close()
