"""VirtualDrone (§3.2): simple kinematic model + sensors + fault injector.

The same logic must be replicated in the Wokwi firmware (Stage 7).
"""
from __future__ import annotations

import logging
import math
from collections import deque
from typing import Any

import numpy as np

from common import messages
from drone_sim.faults import Fault, FaultInjector
from drone_sim.scenario import Scenario
from drone_sim.sensors import BaroSensor, GpsSensor, Sensor, ThermalSensor, Truth

log = logging.getLogger(__name__)


class VirtualDrone:
    def __init__(self, cfg: dict[str, Any], drone_id: str, scenario: Scenario,
                 start_xy: tuple[float, float], seed: int | np.random.SeedSequence):
        sw = cfg["swarm"]
        self.cfg = cfg
        self.drone_id = drone_id
        self.scenario = scenario
        self.max_speed = sw["max_speed_mps"]
        self.max_climb = sw["max_climb_mps"]
        self.cruise_alt = sw["cruise_alt_m"]
        self.arrival_tol = sw["arrival_tol_m"]
        self.arrival_tol_z = sw["arrival_tol_z_m"]
        self.vel_noise = sw["velocity_noise_mps"]
        self.drain = sw["battery_drain_pct_per_s"]
        self.base = (float(start_xy[0]), float(start_xy[1]))

        # Separate random streams: sensor noise stays identical with or without faults.
        ss = seed if isinstance(seed, np.random.SeedSequence) else np.random.SeedSequence(seed)
        r_gps, r_baro, r_th, r_fault, r_proc = (np.random.default_rng(s) for s in ss.spawn(5))
        self.sensors: dict[str, Sensor] = {
            "gps": GpsSensor(cfg, r_gps),
            "baro": BaroSensor(cfg, r_baro, scenario),
            "thermal": ThermalSensor(cfg, r_th, scenario),
        }
        self.faults = FaultInjector(cfg, r_fault, {k: s.sigma for k, s in self.sensors.items()})
        self.rng_proc = r_proc

        self.truth = Truth(x=self.base[0], y=self.base[1], z=0.0)
        self.cmd_vel = (0.0, 0.0, 0.0)
        self.waypoints: deque[tuple[float, float, float]] = deque()
        self.mode = "IDLE"
        self.battery = 100.0
        self.seq = 0
        self.t = 0.0

    # --- commands (§3.1) ---
    def handle_cmd(self, cmd: dict[str, Any]) -> None:
        name = cmd.get("cmd")
        if name == "set_target":
            self.waypoints.clear()
            pts = cmd.get("waypoints") or [cmd]
            for p in pts:
                self.waypoints.append((float(p["x"]), float(p["y"]), float(p.get("z", self.cruise_alt))))
        elif name == "set_mode":
            if cmd.get("mode") in messages.MODES:
                self.mode = cmd["mode"]
        elif name == "return_to_base":
            self.mode = "RTB"
            self.waypoints.clear()
            self.waypoints.append((self.base[0], self.base[1], 0.0))
        elif name == "inject_fault":
            f = Fault.from_dict({**cmd, "drone_id": self.drone_id}, t_now=self.t)
            self.faults.add(f)
            log.info("%s: fault injected %s", self.drone_id, f.to_dict())
        elif name == "clear_fault":
            self.faults.clear(cmd.get("sensor"), cmd.get("type"))
        elif name == "sync_time":
            pass   # Python drones share the swarm clock; only the Wokwi node shifts its clock (D-85)
        else:
            log.warning("%s: command ignored %s", self.drone_id, cmd)

    # --- physics ---
    def step(self, dt: float, t: float) -> None:
        self.t = t
        tr = self.truth
        if self.waypoints:
            tx, ty, tz = self.waypoints[0]
            dx, dy, dz = tx - tr.x, ty - tr.y, tz - tr.z
            dist = math.hypot(dx, dy)
            speed = min(self.max_speed, dist / dt)
            vx, vy = (dx / dist * speed, dy / dist * speed) if dist > 0 else (0.0, 0.0)
            vz = max(-self.max_climb, min(self.max_climb, dz / dt))
            self.cmd_vel = (vx, vy, vz)
            landed = tz > 0.0 or tr.z == 0.0   # a landing ends only on the ground
            if dist <= self.arrival_tol and abs(dz) <= self.arrival_tol_z and landed:
                self.waypoints.popleft()
                if not self.waypoints and self.mode == "RTB":
                    self.mode = "IDLE"
        else:
            self.cmd_vel = (0.0, 0.0, 0.0)

        airborne = tr.z > 0.0 or any(self.cmd_vel)
        n = self.rng_proc.normal(0.0, self.vel_noise, 2) if airborne else np.zeros(2)
        tr.vx, tr.vy, tr.vz = self.cmd_vel[0] + n[0], self.cmd_vel[1] + n[1], self.cmd_vel[2]
        tr.x += tr.vx * dt
        tr.y += tr.vy * dt
        tr.z = max(0.0, tr.z + tr.vz * dt)
        if airborne:
            self.battery = max(0.0, self.battery - self.drain * dt)

    # --- measurements ---
    def telemetry(self, t: float) -> dict[str, Any] | None:
        """The §7 message, or None if a `dropout` fault on `all` suppresses the message."""
        sections = {}
        for name, sensor in self.sensors.items():
            ch = self.faults.apply(name, sensor.read(self.truth, t), t)
            sections[name] = sensor.to_msg(ch)
        self.seq += 1  # seq increments for lost messages too → the dispatcher sees the gap
        if self.faults.message_dropped(t):
            return None
        d = self.cfg["telemetry"]["decimals"]
        return messages.make_telemetry(
            drone_id=self.drone_id, t=t, seq=self.seq,
            gps=sections["gps"], baro=sections["baro"], thermal=sections["thermal"],
            cmd_vel={k: round(v, d) for k, v in zip(("vx", "vy", "vz"), self.cmd_vel)},
            mode=self.mode, battery_pct=round(self.battery, 1),
        )

    def truth_snapshot(self) -> dict[str, Any]:
        """Ground truth, for evaluation (§12). NOT published over MQTT."""
        tr = self.truth
        return {"drone_id": self.drone_id, "t": self.t, "x": tr.x, "y": tr.y, "z": tr.z,
                "vx": tr.vx, "vy": tr.vy, "vz": tr.vz,
                "T_ground": float(self.scenario.temperature_at(tr.x, tr.y)),
                "faults": [f.to_dict() for f in self.faults.active(self.t)]}
