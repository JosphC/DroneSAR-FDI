"""Victim witness: what each drone's camera actually saw when it passed over a victim.

Works with the simulated GROUND TRUTH (true drone and victim positions, active faults),
so it belongs to the simulator. The result is used only by the operator panel
(`operator_panel`), via `<prefix>/sim/truth`. The dispatcher does not see it (§15).

A "pass" starts when the victim enters the camera's field of view (the disc of radius
`thermal_fov_radius_m` below the drone) and ends when it leaves. For each pass the highest
temperature *reported* in telemetry is kept. If it reached the victim threshold, the camera
"saw it". Otherwise the victim was missed, and the active thermal faults explain why.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any

MAX_PASSES_KEPT = 6           # how many completed passes are kept per victim
MIN_ALT_M = 1.0               # below this altitude the drone is on the ground (takeoff/landing)


@dataclass
class Pass:
    drone_id: str
    t_in: float
    t_out: float | None = None
    min_dist: float = math.inf
    max_reported: float | None = None     # highest t_max reported during the pass
    samples: int = 0
    no_data: int = 0                      # messages without t_max (dropout)
    faults: set[str] = field(default_factory=set)   # active thermal faults, e.g. "stuck"

    def seen(self, threshold: float) -> bool:
        return self.max_reported is not None and self.max_reported >= threshold

    def to_dict(self, threshold: float) -> dict[str, Any]:
        return {"drone_id": self.drone_id, "t_in": round(self.t_in, 1),
                "t_out": None if self.t_out is None else round(self.t_out, 1),
                "min_dist": round(self.min_dist, 1),
                "max_reported": None if self.max_reported is None else round(self.max_reported, 2),
                "samples": self.samples, "no_data": self.no_data,
                "faults": sorted(self.faults), "seen": self.seen(threshold)}


class VictimWatch:
    def __init__(self, cfg: dict[str, Any]):
        self.fov = cfg["scenario"]["thermal_fov_radius_m"]
        self.threshold = cfg["swarm"]["victim_threshold_c"]
        self.open: dict[tuple[int, str], Pass] = {}        # (victim, drone) → pass in progress
        self.done: dict[int, list[Pass]] = {}               # victim → completed passes
        self.first_seen: dict[int, dict[str, Any]] = {}    # victim → first pass with reported heat

    def observe(self, t: float, drones: dict[str, Any], victims: list[Any],
                reported: dict[str, dict[str, Any] | None]) -> None:
        """One telemetry step: `reported[d]` is the message published by the drone (None = suppressed)."""
        ids = {v.id for v in victims}
        for key in [k for k in self.open if k[0] not in ids]:      # victim removed by the operator
            del self.open[key]
        for v in victims:
            for did, drone in drones.items():
                tr = drone.truth
                dist = math.hypot(tr.x - v.x, tr.y - v.y)
                key = (v.id, did)
                inside = dist <= self.fov and tr.z >= MIN_ALT_M
                p = self.open.get(key)
                if inside:
                    if p is None:
                        p = self.open[key] = Pass(did, t)
                    p.min_dist = min(p.min_dist, dist)
                    p.samples += 1
                    msg = reported.get(did)
                    t_max = None if msg is None else msg["thermal"]["t_max"]
                    if t_max is None:
                        p.no_data += 1
                    else:
                        p.max_reported = t_max if p.max_reported is None else max(p.max_reported, t_max)
                    p.faults |= {f.type for f in drone.faults.active(t) if f.sensor in ("thermal", "all")}
                    if p.seen(self.threshold) and v.id not in self.first_seen:
                        self.first_seen[v.id] = {"drone_id": did, "t": round(t, 1)}
                elif p is not None:
                    p.t_out = t
                    lst = self.done.setdefault(v.id, [])
                    lst.append(p)
                    del lst[:-MAX_PASSES_KEPT]
                    del self.open[key]

    def snapshot(self, victims: list[Any]) -> list[dict[str, Any]]:
        out = []
        for v in victims:
            passes = self.done.get(v.id, []) + [p for (vid, _), p in self.open.items() if vid == v.id]
            out.append({"id": v.id, "x": round(v.x, 1), "y": round(v.y, 1), "temp_c": round(v.temp_c, 1),
                        "first_seen": self.first_seen.get(v.id),
                        "passes": [p.to_dict(self.threshold) for p in passes]})
        return out
