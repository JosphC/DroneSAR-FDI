"""Sensor models (§4.3): measurement = truth + noise.

Each sensor works on numeric "channels" (e.g. gps: x, y, alt_m). Faults
(faults.py) are applied on top of the channels, then `to_msg` builds the JSON section from §7.
A sensor in dropout (channels = None) produces `null` fields.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np

from common.physics import alt_from_pressure, pressure_from_alt
from drone_sim.scenario import Scenario


@dataclass
class Truth:
    """True drone state (§4.1). Used only by the simulator and for evaluation."""
    x: float
    y: float
    z: float
    vx: float = 0.0
    vy: float = 0.0
    vz: float = 0.0


Channels = dict[str, float]


class Sensor:
    name = ""
    channels: tuple[str, ...] = ()
    sigma: dict[str, float] = {}

    def __init__(self, cfg: dict[str, Any], rng: np.random.Generator):
        self.rng = rng
        self.decimals = cfg["telemetry"]["decimals"]

    def read(self, truth: Truth, t: float) -> Channels:
        raise NotImplementedError

    def to_msg(self, ch: Channels | None) -> dict[str, Any]:
        if ch is None:
            return {k: None for k in self.channels}
        return {k: round(float(ch[k]), self.decimals) for k in self.channels}


class GpsSensor(Sensor):
    name = "gps"
    channels = ("x", "y", "alt_m")

    def __init__(self, cfg, rng):
        super().__init__(cfg, rng)
        g = cfg["sensors"]["gps"]
        self.sigma = {"x": g["sigma_m"], "y": g["sigma_m"], "alt_m": g["sigma_alt_m"]}
        self.hdop, self.sats = g["hdop_nominal"], g["sats_nominal"]

    def read(self, truth, t):
        n = self.rng.normal(0.0, 1.0, 3)
        return {"x": truth.x + self.sigma["x"] * n[0],
                "y": truth.y + self.sigma["y"] * n[1],
                "alt_m": truth.z + self.sigma["alt_m"] * n[2]}

    def to_msg(self, ch):
        msg = super().to_msg(ch)
        msg["hdop"] = self.hdop if ch is not None else None
        msg["sats"] = self.sats if ch is not None else 0
        return msg


class BaroSensor(Sensor):
    """Altitude is computed relative to a fixed reference P0, so weather drift of the
    base pressure shows up as a slow altitude error, like on a real barometer."""
    name = "baro"
    channels = ("alt_m",)

    def __init__(self, cfg, rng, scenario: Scenario):
        super().__init__(cfg, rng)
        self.sigma = {"alt_m": cfg["sensors"]["baro"]["sigma_alt_m"]}
        self.scenario = scenario
        self.p0_ref = cfg["scenario"]["p0_hpa"]

    def read(self, truth, t):
        p_true = pressure_from_alt(truth.z, self.scenario.base_pressure_hpa(t))
        h = alt_from_pressure(p_true, self.p0_ref)
        return {"alt_m": h + self.sigma["alt_m"] * self.rng.normal()}

    def to_msg(self, ch):
        if ch is None:
            return {"pressure_hpa": None, "alt_m": None}
        return {"pressure_hpa": round(pressure_from_alt(ch["alt_m"], self.p0_ref), self.decimals),
                "alt_m": round(float(ch["alt_m"]), self.decimals)}


class ThermalSensor(Sensor):
    name = "thermal"
    channels = ("t_max", "t_mean")

    def __init__(self, cfg, rng, scenario: Scenario):
        super().__init__(cfg, rng)
        s = cfg["sensors"]["thermal"]["sigma_c"]
        self.sigma = {"t_max": s, "t_mean": s}
        self.scenario = scenario

    def read(self, truth, t):
        t_max, t_mean = self.scenario.thermal_view(truth.x, truth.y)
        n = self.rng.normal(0.0, 1.0, 2)
        return {"t_max": t_max + self.sigma["t_max"] * n[0],
                "t_mean": t_mean + self.sigma["t_mean"] * n[1]}
