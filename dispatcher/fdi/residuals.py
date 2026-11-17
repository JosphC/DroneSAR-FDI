"""Residual generation (§5.1): r = measured − estimated.

The input is exclusively the received telemetry (§15). Streams produced per drone:

  gps_model_x/y  GPS vs the kinematically predicted position. The reference is anchored to GPS with an
                 alpha-beta filter while GPS is trusted (§16.3); otherwise pure dead-reckoning.
  alt_baro_gps   baro altitude − GPS altitude − the common weather offset estimated from the swarm
  baro_dyn       baro vs the reference integrated from the commanded vz (dynamic consistency)
  swarm_baro     (baro − z_DR) vs the median of the same quantity over neighbors (detects baro drift)
  thermal_local  t_mean vs the consensus thermal map
  thermal_swarm  t_mean vs the swarm median, only when the map has no data; the background differs between
                 areas, so the stream is checked only with the threshold test (gross errors)

The references (GPS, baro) start with a warm-up phase: α_effective = max(α, 1/n), i.e.
the cumulative mean of the first samples, so the error of the first sample does not persist.

`z_DR` is the altitude obtained by integrating the commanded vertical speed. The drones
start on the ground at t = 0, so a first message with t ≤ boot_window_s gives z_DR = vz·t.
"""
from __future__ import annotations

import math
from collections import defaultdict, deque
from dataclasses import dataclass, field
from typing import Any

import numpy as np

STREAMS = ("gps_model_x", "gps_model_y", "alt_baro_gps", "baro_dyn", "swarm_baro", "thermal_local", "thermal_swarm")

Residual = tuple[float, float]          # (r, sigma)


def _median(vals: list[float]) -> float:
    """Same result as np.median for a short list, without the array conversion."""
    s = sorted(vals)
    n = len(s)
    return s[n // 2] if n % 2 else (s[n // 2 - 1] + s[n // 2]) / 2


class ThermalMap:
    """Consensus thermal map over cells of `cell_m`, built from samples
    (t, drone, x, y, t_mean) of trusted thermal sensors."""

    def __init__(self, cell_m: float, radius_m: float, min_samples: int, max_per_cell: int, self_exclude_s: float):
        self.cell_m, self.radius_m = cell_m, radius_m
        self.min_samples, self.self_exclude_s = min_samples, self_exclude_s
        self._cells: dict[tuple[int, int], deque] = defaultdict(lambda: deque(maxlen=max_per_cell))
        self._reach = math.ceil(radius_m / cell_m)

    def _key(self, x: float, y: float) -> tuple[int, int]:
        return int(math.floor(x / self.cell_m)), int(math.floor(y / self.cell_m))

    def add(self, drone: str, now: float, x: float, y: float, value: float) -> None:
        self._cells[self._key(x, y)].append((now, drone, x, y, value))

    def expected(self, drone: str, now: float, x: float, y: float) -> float | None:
        ci, cj = self._key(x, y)
        r2 = self.radius_m ** 2
        t_excl = now - self.self_exclude_s
        cells, reach = self._cells, self._reach
        vals = []
        add = vals.append
        for i in range(ci - reach, ci + reach + 1):
            for j in range(cj - reach, cj + reach + 1):
                cell = cells.get((i, j))
                if not cell:
                    continue
                for (ts, d, sx, sy, v) in cell:
                    dx, dy = sx - x, sy - y
                    if dx * dx + dy * dy <= r2 and not (d == drone and ts > t_excl):
                        add(v)
        return float(np.mean(vals)) if len(vals) >= self.min_samples else None

    def purge(self, drone: str, since: float) -> int:
        """Removes a drone's contributions from `since` onward (thermal sensor declared faulty)."""
        n = 0
        for key, dq in self._cells.items():
            keep = [s for s in dq if not (s[1] == drone and s[0] >= since)]
            n += len(dq) - len(keep)
            dq.clear()
            dq.extend(keep)
        return n


@dataclass
class _Track:
    t: float | None = None
    now: float | None = None
    cmd: np.ndarray = field(default_factory=lambda: np.zeros(3))
    ref_xy: np.ndarray | None = None
    vbias: np.ndarray = field(default_factory=lambda: np.zeros(2))
    ref_b: float | None = None
    n_gps: int = 0                       # samples absorbed into the reference (warm-up)
    boost: int = 0                       # remaining samples with fast re-anchoring after a maneuver
    boost_b: int = 0                     # same for the baro reference (vertical maneuver)
    t_anchor: float | None = None        # last absorption of a GPS sample into the reference
    n_baro: int = 0
    z_dr: float = 0.0
    bmd: float | None = None             # smoothed (baro − z_DR), for the weather consensus
    baro_trusted: bool = True
    t_mean: float | None = None
    thermal_trusted: bool = True


class ResidualGenerator:
    def __init__(self, cfg: dict[str, Any]):
        f = cfg["fdi"]
        self.sig = f["sigma"]
        self.gate = f["gate_z"]
        self.alpha, self.beta, self.alpha_b = f["gps_ref_alpha"], f["gps_ref_beta"], f["baro_ref_alpha"]
        self.radius = f["swarm_neighbor_radius_m"]
        self.min_peers = f["swarm_min_peers"]
        self.lam = f["swarm_smooth_lambda"]
        self.max_age = f["peer_max_age_s"]
        self.gap_reset_s = f["timeout"]["missing_msgs"] / cfg["telemetry"]["rate_hz"]
        self.level_alts = (0.0, cfg["swarm"]["cruise_alt_m"])
        self.level_snap_m = f["level_snap_m"]
        self.boot_window_s = f["boot_window_s"]
        self.maneuver_dv = f["maneuver_dv_mps"]
        self.maneuver_alpha = f["maneuver_alpha"]
        self.maneuver_samples = f["maneuver_samples"]
        self.dr_growth = f["dr_sigma_growth"]
        self.map = ThermalMap(f["thermal_map_cell_m"], f["thermal_map_radius_m"], f["thermal_map_min_samples"],
                              f["thermal_map_max_per_cell"], f["thermal_self_exclude_s"])
        self.tracks: dict[str, _Track] = {}

    def position(self, drone: str) -> tuple[float, float] | None:
        tr = self.tracks.get(drone)
        return None if tr is None or tr.ref_xy is None else (float(tr.ref_xy[0]), float(tr.ref_xy[1]))

    def altitude(self, drone: str) -> float | None:
        tr = self.tracks.get(drone)
        return None if tr is None else tr.z_dr

    def _peers(self, drone: str, now: float, attr: str, trust_attr: str) -> list[float]:
        me = self.tracks[drone]
        out = []
        for d, p in self.tracks.items():
            v = getattr(p, attr)
            if d == drone or v is None or not getattr(p, trust_attr) or p.now is None or now - p.now > self.max_age:
                continue
            if me.ref_xy is not None and p.ref_xy is not None and np.hypot(*(me.ref_xy - p.ref_xy)) > self.radius:
                continue
            out.append(v)
        return out

    def _init(self, tr: _Track, msg: dict[str, Any], drone: str, now: float) -> None:
        g, b = msg["gps"], msg["baro"]["alt_m"]
        tr.ref_xy = None if g["x"] is None or g["y"] is None else np.array([g["x"], g["y"]], dtype=float)
        tr.vbias = np.zeros(2)
        tr.ref_b = b
        tr.n_gps = 0 if tr.ref_xy is None else 1
        tr.n_baro = 0 if b is None else 1
        tr.t_anchor = msg["t"]
        if tr.t is None and msg["t"] <= self.boot_window_s:
            tr.z_dr = max(0.0, msg["cmd_vel"]["vz"] * msg["t"])   # start from the ground at t = 0
        elif tr.t is None and msg["mode"] == "IDLE" and msg["cmd_vel"]["vz"] == 0.0:
            tr.z_dr = 0.0                    # IDLE with no command ⇒ on the ground (e.g. a Wokwi node connected late)
        else:                                # resuming in the air: from weather-corrected baro, otherwise GPS
            peers = self._peers(drone, now, "bmd", "baro_trusted")
            if b is not None and len(peers) >= self.min_peers:
                tr.z_dr = max(0.0, b - _median(peers))
            elif g.get("alt_m") is not None:
                tr.z_dr = max(0.0, g["alt_m"])

    def reanchor(self, drone: str, sensor: str) -> None:
        """The sensor reference is re-initialized from the next measurement and restarts warm-up
        (α = 1/n): the error accumulated on dead-reckoning while the sensor was faulty does not stay in the residual.
        Called on return to OK and at the end of a step-like GPS fault."""
        tr = self.tracks.get(drone)
        if tr is None:
            return
        if sensor == "gps":
            tr.ref_xy, tr.n_gps = None, 0
        elif sensor == "baro":
            tr.ref_b, tr.n_baro = None, 0

    def update(self, msg: dict[str, Any], trust: dict[str, bool], now: float) -> dict[str, Residual | None]:
        drone, t = msg["drone_id"], msg["t"]
        tr = self.tracks.setdefault(drone, _Track())
        out: dict[str, Residual | None] = {s: None for s in STREAMS}
        cmd = np.array([msg["cmd_vel"]["vx"], msg["cmd_vel"]["vy"], msg["cmd_vel"]["vz"]], dtype=float)
        g, b = msg["gps"], msg["baro"]["alt_m"]
        gps_xy = None if g["x"] is None or g["y"] is None else np.array([g["x"], g["y"]], dtype=float)

        fresh = tr.t is None or t <= tr.t or t - tr.t > self.gap_reset_s + 1e-9
        if fresh:
            self._init(tr, msg, drone, now)
        else:
            dt = t - tr.t
            v = 0.5 * (tr.cmd + cmd)        # horizontal: mean commanded velocity over the interval
            # When the command changed within the interval is unknown: during a maneuver the
            # prediction error can reach 0.5·|Δv|·dt; we add it to σ and re-anchor faster.
            dv = float(np.hypot(*(cmd[:2] - tr.cmd[:2])))
            model_err = 0.5 * dv * dt
            if dv > self.maneuver_dv:
                tr.boost = self.maneuver_samples
            # on dead-reckoning, the reference uncertainty grows ~ k·√(time since last anchoring)
            dr_age = max(0.0, t - (tr.t_anchor if tr.t_anchor is not None else t))
            sig_gps = float(np.sqrt(self.sig["gps_model"] ** 2 + model_err ** 2 + self.dr_growth ** 2 * dr_age))
            # --- GPS vs kinematic model ---
            if tr.ref_xy is None:
                if gps_xy is not None:
                    tr.ref_xy, tr.n_gps, tr.t_anchor = gps_xy, 1, t
            else:
                pred = tr.ref_xy + (v[:2] + tr.vbias) * dt
                if gps_xy is not None:
                    r = gps_xy - pred
                    out["gps_model_x"] = (float(r[0]), sig_gps)
                    out["gps_model_y"] = (float(r[1]), sig_gps)
                    if trust["gps"] and np.max(np.abs(r)) / sig_gps <= self.gate:
                        tr.n_gps += 1
                        alpha = max(self.alpha, 1.0 / tr.n_gps, self.maneuver_alpha if tr.boost else 0.0)
                        tr.ref_xy = pred + alpha * r
                        tr.t_anchor = t
                        tr.vbias = tr.vbias + self.beta * r / dt
                    else:
                        tr.ref_xy = pred
                else:
                    tr.ref_xy = pred
            tr.boost = max(0, tr.boost - 1)
            # --- baro: dynamic consistency ---
            # Vertical: the velocity from the current message (vz changes come from commands). The
            # exact moment of the change within the interval is unknown ⇒ during a vertical maneuver σ includes
            # 0.5·|Δvz|·dt, and the baro reference re-anchors quickly for a few samples.
            vz = cmd[2]
            dvz = abs(cmd[2] - tr.cmd[2])
            if dvz > self.maneuver_dv:
                tr.boost_b = self.maneuver_samples
            sig_b = float(np.hypot(self.sig["baro_dyn"], 0.5 * dvz * dt))
            tr.z_dr = max(0.0, tr.z_dr + vz * dt)
            if tr.cmd[2] == 0.0 and cmd[2] == 0.0:
                # Level flight: integration errors at the ends of the climb accumulate in
                # z_DR; we snap it to the commanded altitude (cruise or ground), §5.5.
                for z_cmd in self.level_alts:
                    if abs(tr.z_dr - z_cmd) <= self.level_snap_m:
                        tr.z_dr = z_cmd
            if tr.ref_b is None:
                tr.ref_b = b
                tr.n_baro = 0 if b is None else 1
            else:
                pred_b = tr.ref_b + vz * dt
                if b is not None:
                    r = b - pred_b
                    out["baro_dyn"] = (float(r), sig_b)
                    if trust["baro"] and abs(r) / sig_b <= self.gate:
                        tr.n_baro += 1
                        tr.ref_b = pred_b + max(self.alpha_b, 1.0 / tr.n_baro,
                                                self.maneuver_alpha if tr.boost_b else 0.0) * r
                    else:
                        tr.ref_b = pred_b
                else:
                    tr.ref_b = pred_b
            tr.boost_b = max(0, tr.boost_b - 1)

        # --- baro vs swarm and baro vs GPS (common weather offset removed via the neighbor median) ---
        tr.now = now
        tr.baro_trusted = trust["baro"]
        if b is not None:
            own = b - tr.z_dr
            peers = self._peers(drone, now, "bmd", "baro_trusted")
            z_sw = None
            if len(peers) >= self.min_peers:
                c = _median(peers)
                out["swarm_baro"] = (own - c, self.sig["swarm_baro"])
                z_sw = (own - c) / self.sig["swarm_baro"]
                if g.get("alt_m") is not None:
                    out["alt_baro_gps"] = (b - g["alt_m"] - c, self.sig["alt_baro_gps"])
            if trust["baro"] and (z_sw is None or abs(z_sw) <= self.gate):
                tr.bmd = own if tr.bmd is None else (1 - self.lam) * tr.bmd + self.lam * own

        # --- thermal vs consensus map ---
        tm = msg["thermal"]["t_mean"]
        tr.thermal_trusted = trust["thermal"]
        tr.t_mean = tm
        if tm is not None and tr.ref_xy is not None:
            x, y = float(tr.ref_xy[0]), float(tr.ref_xy[1])
            exp = self.map.expected(drone, now, x, y)
            if exp is not None:
                out["thermal_local"] = (tm - exp, self.sig["thermal_local"])
            else:
                peers = self._peers(drone, now, "t_mean", "thermal_trusted")
                if len(peers) >= self.min_peers:
                    out["thermal_swarm"] = (tm - _median(peers), self.sig["thermal_swarm"])
            res = out["thermal_local"] or out["thermal_swarm"]
            if trust["thermal"] and (res is None or abs(res[0] / res[1]) <= self.gate):
                self.map.add(drone, now, x, y, tm)

        tr.t, tr.cmd = t, cmd
        return out
