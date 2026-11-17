"""Dispatcher state (§3.3): latest measurements, sliding-window history,
the state of each drone and each sensor.

Contains ONLY what arrived over MQTT. Has no access to the simulated ground truth (§15).
"""
from __future__ import annotations

import threading
import time
from collections import deque
from dataclasses import dataclass, field
from typing import Any

SENSORS = ("gps", "baro", "thermal")
SENSOR_STATES = ("OK", "SUSPECT", "FAULTY", "RECOVERING")


@dataclass
class DroneRecord:
    drone_id: str
    history: deque
    status: str = "unknown"            # online / offline / unknown
    last: dict[str, Any] | None = None
    last_seq: int | None = None
    last_rx_wall: float | None = None
    n_rx: int = 0
    n_lost: int = 0
    n_stale: int = 0                   # duplicates or out-of-order arrivals
    sensor_state: dict[str, str] = field(default_factory=lambda: {s: "OK" for s in SENSORS})

    @property
    def last_t(self) -> float | None:
        return self.last["t"] if self.last else None


@dataclass(frozen=True)
class RxResult:
    accepted: bool
    lost: int = 0          # messages missing before this one (gap in seq)
    new_drone: bool = False


class StateStore:
    def __init__(self, cfg: dict[str, Any]):
        self.history_len = cfg["dispatcher"]["history_len"]
        self._drones: dict[str, DroneRecord] = {}
        self._lock = threading.RLock()

    def _record(self, drone_id: str) -> tuple[DroneRecord, bool]:
        rec = self._drones.get(drone_id)
        if rec is None:
            rec = DroneRecord(drone_id, deque(maxlen=self.history_len))
            self._drones[drone_id] = rec
            return rec, True
        return rec, False

    def update_telemetry(self, msg: dict[str, Any], rx_wall: float | None = None) -> RxResult:
        with self._lock:
            rec, new = self._record(msg["drone_id"])
            seq = msg["seq"]
            if rec.last_seq is not None and seq <= rec.last_seq:
                rec.n_stale += 1
                return RxResult(False, new_drone=new)
            lost = seq - rec.last_seq - 1 if rec.last_seq is not None else 0
            rec.n_lost += lost
            rec.n_rx += 1
            rec.last_seq = seq
            rec.last = msg
            rec.last_rx_wall = time.monotonic() if rx_wall is None else rx_wall
            rec.history.append(msg)
            return RxResult(True, lost, new)

    def set_status(self, drone_id: str, status: str) -> bool:
        """Returns True if the state changed. When coming back online (restart),
        seq numbering may start over, so we reset its tracking."""
        with self._lock:
            rec, _ = self._record(drone_id)
            changed = rec.status != status
            if changed and status == "online" and rec.status == "offline":
                rec.last_seq = None
            rec.status = status
            return changed

    def set_sensor_state(self, drone_id: str, sensor: str, state: str) -> None:
        if state not in SENSOR_STATES:
            raise ValueError(f"unknown state: {state}")
        with self._lock:
            self._record(drone_id)[0].sensor_state[sensor] = state

    def get(self, drone_id: str) -> DroneRecord | None:
        with self._lock:
            return self._drones.get(drone_id)

    def drone_ids(self) -> list[str]:
        with self._lock:
            return sorted(self._drones)

    def series(self, drone_id: str, path: str, n: int | None = None) -> list[tuple[float, Any]]:
        """History (t, value) for a dotted field, e.g. 'gps.x' or 'baro.alt_m'."""
        keys = path.split(".")
        with self._lock:
            rec = self._drones.get(drone_id)
            hist = list(rec.history) if rec else []
        if n is not None:
            hist = hist[-n:]
        out = []
        for msg in hist:
            v: Any = msg
            for k in keys:
                v = v.get(k) if isinstance(v, dict) else None
            out.append((msg["t"], v))
        return out

    def sim_time(self) -> float | None:
        """Estimate of the simulation time: the largest `t` received."""
        with self._lock:
            ts = [r.last_t for r in self._drones.values() if r.last_t is not None]
        return max(ts) if ts else None

    def summary(self) -> dict[str, dict[str, Any]]:
        with self._lock:
            return {d: {"status": r.status, "rx": r.n_rx, "lost": r.n_lost, "stale": r.n_stale,
                        "t": r.last_t, "mode": r.last["mode"] if r.last else None,
                        "sensors": dict(r.sensor_state)}
                    for d, r in sorted(self._drones.items())}
