"""Statistical detectors (§5.2). All take normalized residuals z = r/σ,
except StuckDetector (the raw measurement) and the timeout (arrival times).

  KOfN           |z| > z_max in at least k of the last n samples       → jumps, spikes
  Cusum          two-sided, capped CUSUM                                → small bias, drift
  Ewma           EWMA with control limits                               → drift (alternative)
  VarianceRatio  var(z) over window / 1 > threshold                     → noise
  StuckDetector  var(measurement) over window ≈ 0                       → stuck
  timed_out      missing messages beyond a threshold                    → dropout
"""
from __future__ import annotations

from collections import deque
from typing import Any

import numpy as np


class KOfN:
    def __init__(self, z_max: float, k: int, n: int):
        self.z_max, self.k = z_max, k
        self.win: deque[bool] = deque(maxlen=n)

    def update(self, z: float) -> bool:
        self.win.append(abs(z) > self.z_max)
        return self.alarm

    @property
    def alarm(self) -> bool:
        return sum(self.win) >= self.k


class Cusum:
    def __init__(self, k: float, h: float, cap: float):
        self.k, self.h, self.cap = k, h, cap
        self.sp = self.sn = 0.0

    def update(self, z: float) -> bool:
        self.sp = min(self.cap, max(0.0, self.sp + z - self.k))
        self.sn = min(self.cap, max(0.0, self.sn - z - self.k))
        return self.alarm

    @property
    def alarm(self) -> bool:
        return self.sp > self.h or self.sn > self.h


class Ewma:
    def __init__(self, lam: float, L: float):
        self.lam = lam
        self.limit = L * np.sqrt(lam / (2.0 - lam))
        self.e = 0.0

    def update(self, z: float) -> bool:
        self.e = self.lam * z + (1.0 - self.lam) * self.e
        return self.alarm

    @property
    def alarm(self) -> bool:
        return abs(self.e) > self.limit


def _var(win: deque[float]) -> float:
    """Population variance of a short window. Plain Python: np.var on a deque converts it to an
    array on every call, which dominated the FDI run time (~127k calls per experiment)."""
    n = len(win)
    m = sum(win) / n
    return sum((x - m) * (x - m) for x in win) / n


class VarianceRatio:
    def __init__(self, n: int, ratio_max: float):
        self.ratio_max = ratio_max
        self.win: deque[float] = deque(maxlen=n)
        self.alarm = False          # recomputed only when the window changes

    def update(self, z: float) -> bool:
        self.win.append(z)
        self.alarm = len(self.win) == self.win.maxlen and _var(self.win) > self.ratio_max
        return self.alarm


class StuckDetector:
    """On the raw measurement: a frozen value has variance ~0, far below the nominal σ²."""

    def __init__(self, n: int, sigma: float, var_ratio_min: float):
        self.limit = var_ratio_min * sigma ** 2
        self.win: deque[float] = deque(maxlen=n)
        self.alarm = False          # recomputed only when the window changes

    def update(self, value: float | None) -> bool:
        if value is None:
            self.win.clear()
        else:
            self.win.append(value)
        self.alarm = len(self.win) == self.win.maxlen and _var(self.win) < self.limit
        return self.alarm


def timed_out(last_rx: float | None, now: float, timeout_s: float) -> bool:
    return last_rx is not None and now - last_rx > timeout_s


DETECTOR_NAMES = ("threshold", "cusum", "ewma", "variance")


class DetectorBank:
    """The detector set for one residual stream. An unavailable residual (None)
    does not change the detectors' state, but does not raise alarms either: an alarm "held" on
    stale data could be confirmed without new evidence."""

    def __init__(self, cfg: dict[str, Any], only: tuple[str, ...] | None = None):
        f = cfg["fdi"]
        k, n = f["threshold"]["k_of_n"]
        self.detectors: dict[str, Any] = {
            "threshold": KOfN(f["threshold"]["z_max"], k, n),
            "cusum": Cusum(f["cusum"]["k"], f["cusum"]["h"], f["cusum"]["cap"]),
            "variance": VarianceRatio(f["window_n"], f["variance"]["ratio_max"]),
        }
        if f["ewma"]["enabled"]:
            self.detectors["ewma"] = Ewma(f["ewma"]["lambda"], f["ewma"]["L"])
        if only is not None:
            self.detectors = {k: v for k, v in self.detectors.items() if k in only}

    def update(self, z: float | None) -> dict[str, bool]:
        if z is None:
            return {name: False for name in self.detectors}
        return {name: d.update(z) for name, d in self.detectors.items()}
