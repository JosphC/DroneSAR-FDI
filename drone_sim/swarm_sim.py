"""Runs N virtual drones with a shared simulation clock (§3.2, §16.5).

Examples:
  python -m drone_sim.swarm_sim --n 5                       # real time, publishes over MQTT
  python -m drone_sim.swarm_sim --n 5 --time-scale 10 --demo --duration 120
  python -m drone_sim.swarm_sim --scenario experiments/scenarios/gps_bias.yaml
"""
from __future__ import annotations

import argparse
import logging
import queue
import threading
from typing import Any, Callable

import numpy as np
import yaml

from common.clock import SimClock
from common.config import load_config, setup_logging
from drone_sim.drone import VirtualDrone
from drone_sim.faults import Fault
from drone_sim.mqtt_node import DroneMqttNode, SimOperatorLink
from drone_sim.scenario import Scenario
from drone_sim.victim_watch import VictimWatch

log = logging.getLogger(__name__)

TelemetrySink = Callable[[dict[str, Any]], None]


class SwarmSim:
    def __init__(self, cfg: dict[str, Any], n_drones: int | None = None, clock: SimClock | None = None):
        sw = cfg["swarm"]
        # 0 is valid: the world alone (victims, ground truth) next to the Wokwi node
        n = sw["n_drones"] if n_drones is None else n_drones
        self.cfg = cfg
        # The seed of drone i does not depend on the total number of drones.
        ss_scenario, ss_drones = np.random.SeedSequence(cfg["seed"]).spawn(2)
        self.scenario = Scenario(cfg, np.random.default_rng(ss_scenario))
        bx, by = sw["base_xy_m"]
        self.drones: dict[str, VirtualDrone] = {}
        for i, ss in enumerate(ss_drones.spawn(n)):
            did = f"{sw['id_prefix']}{i + 1}"
            self.drones[did] = VirtualDrone(cfg, did, self.scenario, (bx + i * sw["start_spacing_m"], by), ss)
        self.clock = clock or SimClock.from_config(cfg)
        self.steps_per_tx = max(1, round(1.0 / (cfg["telemetry"]["rate_hz"] * self.clock.dt)))
        self.sinks: list[TelemetrySink] = []
        self.nodes: dict[str, DroneMqttNode] = {}
        self.operator: SimOperatorLink | None = None
        self.watch: VictimWatch | None = None     # active only with the operator panel (live)
        self._cmd_q: queue.Queue = queue.Queue()
        self._stop = threading.Event()

    # --- inputs ---
    def submit_cmd(self, drone_id: str, cmd: dict[str, Any]) -> None:
        """Thread-safe; the command is applied at the start of the next telemetry period."""
        self._cmd_q.put((drone_id, cmd))

    def submit_victim_cmd(self, cmd: dict[str, Any]) -> None:
        """Thread-safe: {"cmd": "add", "x", "y", "temp_c"?} | {"cmd": "remove", "id"} | {"cmd": "clear"}."""
        self._cmd_q.put((None, cmd))

    def _handle_victim_cmd(self, cmd: dict[str, Any]) -> None:
        sc = self.scenario
        try:
            if cmd.get("cmd") == "add":
                lo, hi = self.cfg["scenario"]["victim_temp_c"]
                v = sc.add_victim(cmd["x"], cmd["y"], cmd.get("temp_c", (lo + hi) / 2.0))
                log.info("victim #%d added at (%.0f, %.0f), %.1f °C", v.id, v.x, v.y, v.temp_c)
            elif cmd.get("cmd") == "remove":
                if sc.remove_victim(int(cmd["id"])):
                    log.info("victim #%s removed", cmd["id"])
            elif cmd.get("cmd") == "clear":
                sc.victims = []
                log.info("all victims removed")
            else:
                log.warning("unknown victim command: %s", cmd)
        except (KeyError, TypeError, ValueError) as e:
            log.warning("invalid victim command %s: %s", cmd, e)

    def enable_watch(self) -> None:
        self.watch = VictimWatch(self.cfg)

    def truth(self) -> dict[str, Any]:
        """Ground truth for the operator panel (§15: only the simulator and the operator see it)."""
        t = self.clock.t
        drones = {}
        for did, d in self.drones.items():
            tr = d.truth
            drones[did] = {"x": round(tr.x, 1), "y": round(tr.y, 1), "z": round(tr.z, 1),
                           "faults": [{"sensor": f.sensor, "type": f.type} for f in d.faults.active(t)]}
        victims = (self.watch.snapshot(self.scenario.victims) if self.watch else
                   [{"id": v.id, "x": v.x, "y": v.y, "temp_c": v.temp_c} for v in self.scenario.victims])
        return {"t": round(t, 2), "fov_m": self.cfg["scenario"]["thermal_fov_radius_m"],
                "threshold_c": self.cfg["swarm"]["victim_threshold_c"], "drones": drones, "victims": victims}

    def schedule_faults(self, faults: list[dict[str, Any]]) -> None:
        for d in faults:
            f = Fault.from_dict(d)
            if f.drone_id not in self.drones:
                raise ValueError(f"the scenario has a fault on {f.drone_id}, but the swarm has only "
                                 f"{len(self.drones)} drones ({', '.join(self.drones) or 'none'})")
            self.drones[f.drone_id].faults.add(f)

    def connect_mqtt(self) -> None:
        # Connect in parallel, patiently: a public broker may take a few seconds to respond.
        timeout = 20.0
        for did in self.drones:
            node = DroneMqttNode(self.cfg, did, on_cmd=lambda c, d=did: self.submit_cmd(d, c))
            node.begin()
            self.nodes[did] = node
            self.sinks.append(lambda m, n=node, d=did: n.publish_telemetry(m) if m["drone_id"] == d else None)
        self.operator = SimOperatorLink(self.cfg, self.submit_victim_cmd)
        self.operator.start(timeout)
        for node in self.nodes.values():
            node.wait(timeout)
        self.enable_watch()

    # --- loop ---
    def step(self) -> list[dict[str, Any]]:
        # Commands are applied only at a telemetry period boundary (right after a
        # message), so that `cmd_vel` in the next message was valid over the whole interval.
        # The dispatcher integrates z_DR under this assumption; live, a command applied in the
        # middle of the interval leaves an error of up to Δvz·Δt in z_DR (D-75). In
        # fast-forward, commands arrive at the boundary anyway, so the behavior is the same.
        while self.clock.step % self.steps_per_tx == 0 and not self._cmd_q.empty():
            did, cmd = self._cmd_q.get_nowait()
            if did is None:
                self._handle_victim_cmd(cmd)
            elif did in self.drones:
                self.drones[did].handle_cmd(cmd)
        t = self.clock.tick()
        for d in self.drones.values():
            d.step(self.clock.dt, t)
        out = []
        if self.clock.step % self.steps_per_tx == 0:
            reported: dict[str, dict[str, Any] | None] = {}
            for did, d in self.drones.items():
                msg = d.telemetry(t)
                reported[did] = msg
                if msg is not None:
                    out.append(msg)
                    for sink in self.sinks:
                        sink(msg)
            if self.watch is not None:
                self.watch.observe(t, self.drones, self.scenario.victims, reported)
            if self.operator is not None:
                self.operator.publish_truth(self.truth())
        return out

    def run(self, duration_s: float | None = None) -> None:
        while not self._stop.is_set() and (duration_s is None or self.clock.t < duration_s):
            self.step()

    def stop(self) -> None:
        self._stop.set()

    def close(self) -> None:
        for node in self.nodes.values():
            node.stop()
        self.nodes.clear()
        if self.operator is not None:
            self.operator.stop()
            self.operator = None

    def demo_targets(self) -> None:
        """No planner (Stage 6): each drone crosses the area along its own lane."""
        n = len(self.drones)
        for i, did in enumerate(self.drones):
            x = (i + 0.5) * self.scenario.width / n
            self.submit_cmd(did, {"cmd": "set_target", "waypoints": [
                {"x": x, "y": 0.0}, {"x": x, "y": self.scenario.height}]})
            self.submit_cmd(did, {"cmd": "set_mode", "mode": "SEARCH"})


class SimOutbox:
    """Outputs of a Dispatcher bound in-process to SwarmSim (no MQTT): commands go
    straight into the simulator's queue, dashboard publications are ignored."""

    def __init__(self, sim: SwarmSim):
        self.sim = sim

    def send_cmd(self, drone_id: str, cmd: dict[str, Any]) -> None:
        self.sim.submit_cmd(drone_id, cmd)

    def publish_fdi(self, drone_id: str, state: dict[str, Any]) -> None:
        pass

    def publish_plan(self, plan: dict[str, Any]) -> None:
        pass


def load_scenario_faults(path: str) -> list[dict[str, Any]]:
    with open(path, encoding="utf-8") as f:
        return (yaml.safe_load(f) or {}).get("faults", [])


def main() -> None:
    ap = argparse.ArgumentParser(description="Swarm of virtual drones")
    ap.add_argument("--config", default=None)
    ap.add_argument("--n", type=int, default=None, help="number of drones (default from config)")
    ap.add_argument("--duration", type=float, default=None, help="simulated seconds")
    ap.add_argument("--time-scale", type=float, default=None)
    ap.add_argument("--fast", action="store_true", help="no sleep (§16.5)")
    ap.add_argument("--scenario", default=None, help="YAML with the `faults` list")
    ap.add_argument("--demo", action="store_true", help="the drones cross the area in lanes")
    ap.add_argument("--no-mqtt", action="store_true")
    args = ap.parse_args()

    cfg = load_config(args.config)
    setup_logging(cfg)
    clock = SimClock.from_config(cfg, fast=args.fast or None, time_scale=args.time_scale)
    sim = SwarmSim(cfg, args.n, clock)
    if args.scenario:
        sim.schedule_faults(load_scenario_faults(args.scenario))
    if not args.no_mqtt:
        sim.connect_mqtt()
    if args.demo:
        sim.demo_targets()
    log.info("swarm started: %d drones, fast=%s, time_scale=%s", len(sim.drones), clock.fast, clock.time_scale)
    try:
        sim.run(args.duration)
    except KeyboardInterrupt:
        pass
    finally:
        sim.close()
        log.info("swarm stopped at simulated t=%.1f s", sim.clock.t)


if __name__ == "__main__":
    main()
