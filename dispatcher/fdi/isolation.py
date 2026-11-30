"""Isolation (§5.3): the signature matrix + rule-based classification of the fault type.

Signature matrix (1 = the residual is sensitive to that sensor's fault):

                 r_gps_model  r_alt_baro_gps  r_baro_dyn  r_swarm_baro  r_thermal_local
    gps               1             1             0            0              0
    baro              0             1             1            1              0
    thermal           0             0             0            0              1

r_alt_baro_gps is shared by GPS and baro; it is attributed to GPS only if the
barometer's discriminating residuals (r_baro_dyn, r_swarm_baro, far more sensitive: σ ≈ 0.5 m
vs 3 m) are inactive. A horizontal-only GPS fault activates only r_gps_model.

Besides residuals there is direct per-sensor evidence: `stuck` (variance ≈ 0), `null`
(missing fields), `phys` (physically impossible thermal); for the whole drone: `timeout`.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Iterable

import numpy as np

SENSORS = ("gps", "baro", "thermal")
RESIDUALS = ("r_gps_model", "r_alt_baro_gps", "r_baro_dyn", "r_swarm_baro", "r_thermal_local")

# residual (§5.1) → streams computed in residuals.py
GROUPS: dict[str, tuple[str, ...]] = {
    "r_gps_model": ("gps_model_x", "gps_model_y"),
    "r_alt_baro_gps": ("alt_baro_gps",),
    "r_baro_dyn": ("baro_dyn",),
    "r_swarm_baro": ("swarm_baro",),
    "r_thermal_local": ("thermal_local", "thermal_swarm"),
}

SIGNATURES: dict[str, dict[str, int]] = {
    "gps": {"r_gps_model": 1, "r_alt_baro_gps": 1, "r_baro_dyn": 0, "r_swarm_baro": 0, "r_thermal_local": 0},
    "baro": {"r_gps_model": 0, "r_alt_baro_gps": 1, "r_baro_dyn": 1, "r_swarm_baro": 1, "r_thermal_local": 0},
    "thermal": {"r_gps_model": 0, "r_alt_baro_gps": 0, "r_baro_dyn": 0, "r_swarm_baro": 0, "r_thermal_local": 1},
}

# the stream used for type classification, in order of preference (no tracking filter first)
PRIMARY_STREAMS: dict[str, tuple[str, ...]] = {
    "gps": ("gps_model_x", "gps_model_y"),
    "baro": ("swarm_baro", "baro_dyn"),
    "thermal": ("thermal_local", "thermal_swarm"),
}


@dataclass(frozen=True)
class Evidence:
    active: bool
    confidence: float = 0.0
    reasons: tuple[str, ...] = ()


def residual_alarms(stream_flags: dict[str, dict[str, bool]]) -> dict[str, bool]:
    """A residual is active if any detector of any of its streams is in alarm."""
    return {res: any(any(stream_flags.get(s, {}).values()) for s in streams) for res, streams in GROUPS.items()}


def isolate(active: dict[str, bool], raw: dict[str, set[str]]) -> dict[str, Evidence]:
    baro_disc = active["r_baro_dyn"] or active["r_swarm_baro"]
    evid = {
        "gps": active["r_gps_model"] or (active["r_alt_baro_gps"] and not baro_disc),
        "baro": baro_disc,
        "thermal": active["r_thermal_local"],
    }
    out = {}
    for s in SENSORS:
        reasons = tuple(sorted(raw.get(s, set())))
        sig = SIGNATURES[s]
        cols = [r for r, v in sig.items() if v]
        matched = sum(active[r] for r in cols) / len(cols)
        # penalty: active residuals that are not in the signature and are not explained by another sensor
        if reasons:
            out[s] = Evidence(True, 1.0, reasons)
        elif evid[s]:
            out[s] = Evidence(True, round(max(matched, 0.5), 2), tuple(r for r in cols if active[r]))
        else:
            out[s] = Evidence(False)
    return out


def _best_changepoint_sse(t: np.ndarray, r: np.ndarray, min_seg: int) -> tuple[float, float]:
    """SSE of the best "step" model (flat → other flat) and "hinge" model (flat → ramp)."""
    best_step = best_hinge = float(np.sum((r - r.mean()) ** 2))
    for i in range(min_seg, len(r) - min_seg + 1):
        a, b = r[:i], r[i:]
        best_step = min(best_step, float(np.sum((a - a.mean()) ** 2) + np.sum((b - b.mean()) ** 2)))
        # continuous hinge at t[i]: r = c + k·max(0, t − t[i])
        x = np.maximum(0.0, t - t[i])
        X = np.column_stack([np.ones_like(t), x])
        coef, *_ = np.linalg.lstsq(X, r, rcond=None)
        best_hinge = min(best_hinge, float(np.sum((r - X @ coef) ** 2)))
    return best_step, best_hinge


def classify(sensor: str, reasons: Iterable[str], hist: list[tuple[float, float, float, float | None]],
             t_onset: float, cfg: dict[str, Any]) -> str:
    """Likely fault type (§4.4), from simple rules.

    hist: (t, r, z, measured_value) for the primary stream, from onset − lookback.
    """
    f = cfg["fdi"]
    c = f["classify"]
    reasons = set(reasons)
    if reasons & {"null", "timeout"}:
        return "dropout"
    if "stuck" in reasons:
        return "stuck"
    post = [h for h in hist if h[0] >= t_onset]
    if len(post) < 2 or len(hist) < c["min_samples"]:
        return "bias"
    zp = np.array([h[2] for h in post])
    rp = np.array([h[1] for h in post])
    # 1) mean ≈ 0 and large variance → noise or spikes
    std = float(zp.std(ddof=1))
    if std > np.sqrt(f["variance"]["ratio_max"]) and abs(zp.mean()) < c["noise_mean_max"] * std / np.sqrt(len(zp)):
        exceed = float(np.mean(np.abs(zp) > f["threshold"]["z_max"]))
        return "spike" if exceed < c["spike_frac"] else "noise"
    # 2) scale (baro, thermal): error proportional to the value, better explained by the
    #    value than by time (needs variations of the value, e.g. climbs/descents)
    if sensor != "gps" and len(post) >= 2 * c["min_samples"]:
        vals = np.array([h[3] for h in post], dtype=float)
        if np.ptp(vals) >= c["scale_min_range"]:
            tp = np.array([h[0] for h in post])
            k = float(np.dot(vals, rp) / np.dot(vals, vals))
            sse_scale = float(np.sum((rp - k * vals) ** 2))
            a1, b1 = np.polyfit(tp, rp, 1)
            sse_time = float(np.sum((rp - (a1 * tp + b1)) ** 2))
            if sse_scale < 0.5 * sse_time:
                return "scale"
    # 3) persistent offset: ramp (drift) or step (bias / jump)?
    #    a) after onset the reference is frozen ⇒ a drift shows up as a significant slope;
    #    b) over the whole window: the "hinge" model clearly better than the "step".
    #    Both need enough samples after onset: with only a handful (e.g. a thermal sensor whose map
    #    residual comes in bursts separated by unmapped ground) a ramp is fitted to one or two late
    #    points. Until the data supports a ramp, the simplest explanation (a step) is reported; the
    #    type is re-estimated as more samples arrive.
    if len(post) >= 2 * c["min_samples"]:
        tp = np.array([h[0] for h in post])
        slope, icpt = np.polyfit(tp - tp[0], rp, 1)
        resid = rp - (slope * (tp - tp[0]) + icpt)
        se = np.sqrt(np.sum(resid ** 2) / (len(rp) - 2) / np.sum((tp - tp.mean()) ** 2))
        if se > 0 and abs(slope) / se > c["drift_t"]:
            return "drift"
        t = np.array([h[0] for h in hist])
        r = np.array([h[1] for h in hist])
        sse_step, sse_hinge = _best_changepoint_sse(t - t[0], r, max(2, c["min_samples"] // 2))
        if sse_hinge < c["drift_sse_ratio"] * sse_step:
            return "drift"
    if sensor == "gps":
        return "jump" if abs(rp.mean()) >= c["jump_min_m"] else "bias"
    return "bias"
