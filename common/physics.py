"""Public physical relations (§4.3), used by both the simulator and FDI."""
from __future__ import annotations

BARO_SCALE_M = 44330.0
BARO_EXP = 5.255


def alt_from_pressure(p_hpa: float, p0_hpa: float) -> float:
    """h = 44330 · (1 − (P/P0)^(1/5.255))"""
    return BARO_SCALE_M * (1.0 - (p_hpa / p0_hpa) ** (1.0 / BARO_EXP))


def pressure_from_alt(h_m: float, p0_hpa: float) -> float:
    """Inverse of the barometric formula."""
    return p0_hpa * (1.0 - h_m / BARO_SCALE_M) ** BARO_EXP
