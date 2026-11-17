"""Fault injector (§4.4). Applied on top of the channels measured by the sensors.

The fault is known ONLY to the simulator; FDI has no access to it (§15).

Parameters accepted in `params` (all optional, defaults come from config `faults`):
  bias   : offset                  (scalar or {channel: value})
  jump   : offset                  (GPS; default faults.jump_default_m)
  drift  : rate | rate_m_per_s | rate_c_per_s   (units/s, from t_start)
  scale  : factor
  noise  : sigma                   (default noise_factor · nominal sigma)
  spike  : prob, magnitude
  stuck  : —                       (freezes the last reading before the fault)
  dropout: —                       (sensor="all" ⇒ the telemetry message is no longer sent)
  any    : channels                (list of affected channels; default faults.default_channels)
"""
from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any

import numpy as np

SENSORS = ("gps", "baro", "thermal")
ALL_SENSORS = "all"

APPLICABLE: dict[str, set[str]] = {
    "bias": {"gps", "baro", "thermal"},
    "drift": {"gps", "baro", "thermal"},
    "stuck": set(SENSORS),
    "noise": set(SENSORS),
    "dropout": set(SENSORS) | {ALL_SENSORS},
    "spike": set(SENSORS),
    "scale": {"baro", "thermal"},
    "jump": {"gps"},
}

Channels = dict[str, float]


@dataclass
class Fault:
    drone_id: str
    sensor: str
    type: str
    t_start: float = 0.0
    duration: float | None = None   # None = permanent
    params: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self):
        if self.type not in APPLICABLE:
            raise ValueError(f"unknown fault type: {self.type}")
        if self.sensor not in APPLICABLE[self.type]:
            raise ValueError(f"fault {self.type} does not apply to sensor {self.sensor}")
        if self.duration is not None and self.duration <= 0:
            self.duration = None

    def active(self, t: float) -> bool:
        return t >= self.t_start and (self.duration is None or t < self.t_start + self.duration)

    def ended(self, t: float) -> bool:
        return self.duration is not None and t >= self.t_start + self.duration

    @classmethod
    def from_dict(cls, d: dict[str, Any], t_now: float = 0.0) -> "Fault":
        return cls(drone_id=d["drone_id"], sensor=d["sensor"], type=d["type"],
                   t_start=float(d.get("t_start", t_now)), duration=d.get("duration"),
                   params=dict(d.get("params") or {}))

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


class FaultInjector:
    def __init__(self, cfg: dict[str, Any], rng: np.random.Generator,
                 sigmas: dict[str, dict[str, float]]):
        self.cfg = cfg["faults"]
        self.rng = rng
        self.sigmas = sigmas            # nominal sigma per sensor/channel, for `noise`
        self.faults: list[Fault] = []
        self._last: dict[str, Channels | None] = {}
        self._frozen: dict[int, Channels] = {}

    def add(self, fault: Fault) -> None:
        self.faults.append(fault)

    def clear(self, sensor: str | None = None, type: str | None = None) -> None:
        self.faults = [f for f in self.faults
                       if not ((sensor is None or f.sensor == sensor) and (type is None or f.type == type))]
        live = {id(f) for f in self.faults}
        self._frozen = {k: v for k, v in self._frozen.items() if k in live}

    def active(self, t: float) -> list[Fault]:
        return [f for f in self.faults if f.active(t)]

    def message_dropped(self, t: float) -> bool:
        return any(f.sensor == ALL_SENSORS and f.active(t) for f in self.faults)

    def apply(self, sensor: str, ch: Channels, t: float) -> Channels | None:
        out: Channels | None = dict(ch)
        for f in self.faults:
            if f.sensor != sensor:
                continue
            if not f.active(t):
                if f.ended(t):
                    self._frozen.pop(id(f), None)
                continue
            out = self._apply_one(f, out, t)
            if out is None:
                break
        self._last[sensor] = out
        return out

    # --- implementation of each type ---
    def _param(self, f: Fault, keys: tuple[str, ...], default: Any) -> Any:
        for k in keys:
            if k in f.params:
                return f.params[k]
        return default

    @staticmethod
    def _per_channel(value: Any, c: str) -> float:
        return float(value.get(c, 0.0)) if isinstance(value, dict) else float(value)

    def _apply_one(self, f: Fault, out: Channels, t: float) -> Channels | None:
        if f.type == "dropout":
            return None
        if f.type == "stuck":
            if id(f) not in self._frozen:
                prev = self._last.get(f.sensor)
                self._frozen[id(f)] = dict(prev if prev is not None else out)
            return dict(self._frozen[id(f)])

        channels = f.params.get("channels", self.cfg["default_channels"][f.sensor])
        if isinstance(f.params.get("offset"), dict):
            channels = list(f.params["offset"])
        out = dict(out)
        if f.type in ("bias", "jump"):
            default = self.cfg["bias_default"][f.sensor] if f.type == "bias" else self.cfg["jump_default_m"]
            v = self._param(f, ("offset",), default)
            for c in channels:
                out[c] += self._per_channel(v, c)
        elif f.type == "drift":
            v = self._param(f, ("rate", "rate_m_per_s", "rate_c_per_s"), self.cfg["drift_rate_default"][f.sensor])
            for c in channels:
                out[c] += self._per_channel(v, c) * (t - f.t_start)
        elif f.type == "scale":
            v = self._param(f, ("factor",), self.cfg["scale_default"])
            for c in channels:
                out[c] *= self._per_channel(v, c)
        elif f.type == "noise":
            for c in channels:
                sigma = f.params.get("sigma", self.cfg["noise_factor"] * self.sigmas[f.sensor][c])
                out[c] += self.rng.normal(0.0, self._per_channel(sigma, c))
        elif f.type == "spike":
            prob = self._param(f, ("prob",), self.cfg["spike_prob"])
            if self.rng.random() < prob:
                mag = self._param(f, ("magnitude",), self.cfg["spike_magnitude"][f.sensor])
                sign = 1.0 if self.rng.random() < 0.5 else -1.0
                for c in channels:
                    out[c] += sign * self._per_channel(mag, c)
        return out
