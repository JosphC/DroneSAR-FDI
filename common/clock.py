"""Simulation clock, decoupled from the wall clock (§16.5)."""
from __future__ import annotations

import time
from typing import Any


class SimClock:
    """Simulation time in whole steps of `dt` (no float error accumulation).

    - fast=True: `tick()` does not sleep; the simulation runs as fast as it can.
    - fast=False: `tick()` waits for wall time to reach t / time_scale.
    """

    def __init__(self, dt: float, fast: bool = False, time_scale: float = 1.0):
        if dt <= 0 or time_scale <= 0:
            raise ValueError("dt and time_scale must be > 0")
        self.dt = dt
        self.fast = fast
        self.time_scale = time_scale
        self.step = 0
        self._wall0: float | None = None

    @classmethod
    def from_config(cls, cfg: dict[str, Any], fast: bool | None = None,
                    time_scale: float | None = None) -> "SimClock":
        s = cfg["sim"]
        return cls(s["dt_s"], s["fast"] if fast is None else fast,
                   s["time_scale"] if time_scale is None else time_scale)

    @property
    def t(self) -> float:
        return round(self.step * self.dt, 9)   # otherwise 237 · 0.1 = 23.700000000000003

    def tick(self) -> float:
        if self._wall0 is None:
            self._wall0 = time.monotonic()
        self.step += 1
        if not self.fast:
            delay = self._wall0 + self.t / self.time_scale - time.monotonic()
            if delay > 0:
                time.sleep(delay)
        return self.t
