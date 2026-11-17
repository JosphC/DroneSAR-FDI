"""The scenario (§4.2): search area, thermal field with victims, base pressure.

Contains the simulated GROUND TRUTH. The dispatcher / FDI must not import this module (§15).
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any

import numpy as np


@dataclass(frozen=True)
class Victim:
    x: float
    y: float
    temp_c: float
    id: int = -1


class Scenario:
    def __init__(self, cfg: dict[str, Any], rng: np.random.Generator):
        sc = cfg["scenario"]
        self.width, self.height = (float(v) for v in sc["area_m"])
        self.nx, self.ny = (int(v) for v in sc["grid_cells"])
        self.cell_w = self.width / self.nx
        self.cell_h = self.height / self.ny

        # Thermal background: average of 2D sinusoids with wavelengths ~ thermal_variation_scale_m,
        # hence slow spatial variations, within the thermal_background_c range.
        lo, hi = sc["thermal_background_c"]
        self.bg_mid, self.bg_amp = (lo + hi) / 2.0, (hi - lo) / 2.0
        n = sc["thermal_n_modes"]
        k = 2.0 * math.pi / sc["thermal_variation_scale_m"]
        angles = rng.uniform(0.0, 2.0 * math.pi, n)
        self._kx = k * np.cos(angles)
        self._ky = k * np.sin(angles)
        self._phase = rng.uniform(0.0, 2.0 * math.pi, n)

        m = sc["victim_margin_m"]
        t_lo, t_hi = sc["victim_temp_c"]
        self.victims = [
            Victim(float(rng.uniform(m, self.width - m)), float(rng.uniform(m, self.height - m)),
                   float(rng.uniform(t_lo, t_hi)), i)
            for i in range(sc["n_victims"])
        ]
        self._next_victim_id = len(self.victims)
        self.victim_radius = sc["victim_radius_m"]

        # Thermal "image": points within a disc of radius fov, at a thermal_pixel_m step.
        r, px = sc["thermal_fov_radius_m"], sc["thermal_pixel_m"]
        g = np.arange(-r, r + 1e-9, px)
        gx, gy = np.meshgrid(g, g)
        inside = gx ** 2 + gy ** 2 <= r ** 2
        self._fov_dx, self._fov_dy = gx[inside], gy[inside]

        self.p0_hpa = sc["p0_hpa"]
        period = sc["pressure_drift_period_s"]
        self._p_omega = 2.0 * math.pi / period
        self._p_amp = sc["pressure_drift_hpa_per_s"] / self._p_omega  # maximum slope = drift
        self._p_phase = float(rng.uniform(0.0, 2.0 * math.pi))

    # --- victims placed by the operator during the run (control panel) ---
    def add_victim(self, x: float, y: float, temp_c: float) -> Victim:
        x = min(max(float(x), 0.0), self.width)
        y = min(max(float(y), 0.0), self.height)
        v = Victim(x, y, float(temp_c), self._next_victim_id)
        self._next_victim_id += 1
        self.victims.append(v)
        return v

    def remove_victim(self, victim_id: int) -> bool:
        n = len(self.victims)
        self.victims = [v for v in self.victims if v.id != victim_id]
        return len(self.victims) < n

    # --- thermal field ---
    def background_temp(self, x, y):
        x, y = np.asarray(x, dtype=float), np.asarray(y, dtype=float)
        s = np.sin(np.multiply.outer(x, self._kx) + np.multiply.outer(y, self._ky) + self._phase)
        return self.bg_mid + self.bg_amp * s.mean(axis=-1)

    def temperature_at(self, x, y):
        x, y = np.asarray(x, dtype=float), np.asarray(y, dtype=float)
        bg = self.background_temp(x, y)
        bump = np.zeros_like(bg)
        for v in self.victims:
            d2 = (x - v.x) ** 2 + (y - v.y) ** 2
            bump = np.maximum(bump, (v.temp_c - bg) * np.exp(-d2 / (2.0 * self.victim_radius ** 2)))
        return bg + bump

    def thermal_view(self, x: float, y: float) -> tuple[float, float]:
        """True (t_max, t_mean) of the image below the drone."""
        img = self.temperature_at(x + self._fov_dx, y + self._fov_dy)
        return float(img.max()), float(img.mean())

    # --- weather ---
    def base_pressure_hpa(self, t: float) -> float:
        return self.p0_hpa + self._p_amp * math.sin(self._p_omega * t + self._p_phase)

    # --- grid ---
    def cell_of(self, x: float, y: float) -> tuple[int, int]:
        i = min(max(int(x // self.cell_w), 0), self.nx - 1)
        j = min(max(int(y // self.cell_h), 0), self.ny - 1)
        return i, j

    def cell_center(self, i: int, j: int) -> tuple[float, float]:
        return (i + 0.5) * self.cell_w, (j + 0.5) * self.cell_h
