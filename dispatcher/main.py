"""Dispatcher entry point.

  python -m dispatcher.main                       # FDI + swarm coordination, live over MQTT
  python -m dispatcher.main --time-scale 10       # when the swarm runs with --time-scale 10
  python -m dispatcher.main --no-fdi              # baseline without FDI
  python -m dispatcher.main --duration 60         # stops after 60 real seconds
"""
from __future__ import annotations

import argparse
import logging
import threading
import time
from typing import Any, Protocol

from common.config import load_config, setup_logging
from dispatcher.fdi.engine import FdiEngine
from dispatcher.logger import RunLogger
from dispatcher.mqtt_client import DispatcherMqttClient
from dispatcher.swarm.coordinator import Coordinator
from dispatcher.state_store import StateStore

log = logging.getLogger("dispatcher")


class Outbox(Protocol):
    """The dispatcher's outputs: commands to the drones and publications for the dashboard."""
    def send_cmd(self, drone_id: str, cmd: dict[str, Any]) -> None: ...
    def publish_fdi(self, drone_id: str, state: dict[str, Any]) -> None: ...
    def publish_plan(self, plan: dict[str, Any]) -> None: ...


class NullOutbox:
    def send_cmd(self, drone_id, cmd): pass
    def publish_fdi(self, drone_id, state): pass
    def publish_plan(self, plan): pass


class Dispatcher:
    """Wires the inputs (telemetry, status) to storage, FDI and logging.

    Does not depend on MQTT: the tests and fast-forward experiments can call
    `handle_telemetry` / `handle_status` directly.

    Current time (`now`): in "sim" mode it is the largest `t` received (fast-forward,
    deterministic); in "wall" mode it is the wall clock × time_scale (live demo, where the
    Wokwi node has its own clock).
    """

    def __init__(self, cfg: dict[str, Any], run_logger: RunLogger | None = None,
                 outbox: Outbox | None = None, wall_clock: bool = False, time_scale: float = 1.0):
        self.cfg = cfg
        self.store = StateStore(cfg)
        self.logger = run_logger
        self.outbox = outbox or NullOutbox()
        self.fdi = FdiEngine(cfg) if cfg["fdi"]["enabled"] else None
        self.coordinator = (Coordinator(cfg, self.outbox.send_cmd, self.fdi, self._log_event)
                            if cfg["swarm"]["coordinate"] else None)
        self._last_plan_t: float | None = None
        self._fdi_announced: set[str] = set()
        self._clock_sync: dict[str, float] = {}       # drone → `now` at the last sync_time sent
        self.wall_clock = wall_clock
        self.time_scale = time_scale
        self._wall0 = time.monotonic()
        self._lock = threading.RLock()

    def now(self) -> float:
        if self.wall_clock:
            return (time.monotonic() - self._wall0) * self.time_scale
        return self.store.sim_time() or 0.0

    def handle_telemetry(self, msg: dict[str, Any]) -> None:
        rx_wall = time.time()
        with self._lock:
            res = self.store.update_telemetry(msg)
            if not res.accepted:
                self._log_event("stale_msg", msg["t"], drone_id=msg["drone_id"], seq=msg["seq"])
                return
            if res.new_drone:
                self._log_event("drone_seen", msg["t"], drone_id=msg["drone_id"])
            if res.lost:
                self._log_event("seq_gap", msg["t"], drone_id=msg["drone_id"], seq=msg["seq"], lost=res.lost)
            if self.logger:
                self.logger.log_telemetry(msg, rx_wall)
            now = self.now()
            if self.wall_clock:
                self._maybe_sync_clock(msg, now)
            if self.fdi is not None:
                changes = self.fdi.check_timeouts(now)
                record, more = self.fdi.process(msg, now)
                if self.logger:
                    self.logger.log("residuals", record)
                self._apply_fdi_changes(changes + more)
                did = msg["drone_id"]
                if did not in self._fdi_announced:
                    # The FDI state is retained: without this, subscribers (panel, dashboard, the LEDs of the
                    # Wokwi node) would see the state left over from the previous run until the first
                    # change (D-78). (`res.new_drone` is not enough: the retained status creates the
                    # drone's record before the first telemetry.)
                    self._fdi_announced.add(did)
                    if not more:
                        self.outbox.publish_fdi(did, self.fdi.compact_state(did, now))
            if self.coordinator is not None:
                self.coordinator.update(msg, now)
                self.coordinator.tick(now)
                self._maybe_publish_plan(now)

    def _maybe_sync_clock(self, msg: dict[str, Any], now: float) -> None:
        """Live: a drone whose mission clock is offset from the rest of the swarm receives `sync_time`.

        The simulated weather (base pressure) depends on `t`. The Wokwi node starts at t = 0
        whenever it is restarted and runs slower than real time, so it ends up in different "weather"
        than its neighbors: ~2.5 m of barometric altitude after 900 s, which `swarm_baro` sees
        as a barometer bias (D-85). The reference is the median of the other drones' clocks; a lone
        drone has nobody to sync with."""
        did = msg["drone_id"]
        tol = self.cfg["swarm"]["clock_sync_tol_s"]
        recs = [self.store.get(d) for d in self.store.drone_ids() if d != did]
        others = sorted(r.last_t for r in recs if r is not None and r.last_t is not None and r.status != "offline")
        if not others:
            return
        ref = others[len(others) // 2]
        last = self._clock_sync.get(did)
        if abs(msg["t"] - ref) <= tol or (last is not None and now - last < tol):
            return
        # The reference must be that of the majority of the other drones, and between two clocks that do not
        # match, the one farthest from the dispatcher's clock is moved: with W1 and a single Python
        # drone, we don't want the Python drone to receive the board's clock.
        if 2 * sum(abs(o - ref) <= tol for o in others) <= len(others) or abs(msg["t"] - now) <= abs(ref - now):
            return
        self._clock_sync[did] = now
        self.outbox.send_cmd(did, {"cmd": "sync_time", "t": round(ref, 1)})
        self._log_event("clock_sync", msg["t"], drone_id=did, ref_t=round(ref, 1))
        log.info("clock: %s at t=%.1f, swarm at t=%.1f → sync_time", did, msg["t"], ref)

    def tick(self) -> None:
        """Periodic checks independent of message arrival (link timeout)."""
        with self._lock:
            now = self.now()
            if self.fdi is not None:
                self._apply_fdi_changes(self.fdi.check_timeouts(now))
            if self.coordinator is not None:
                self.coordinator.tick(now)
                self._maybe_publish_plan(now)

    def _maybe_publish_plan(self, now: float) -> None:
        """The plan is published only when it changed, at most once every `plan_period_s`."""
        c = self.coordinator
        if not c.dirty or (self._last_plan_t is not None and now - self._last_plan_t < self.cfg["swarm"]["plan_period_s"]):
            return
        plan = c.plan(now)
        c.dirty = False
        self._last_plan_t = now
        self.outbox.publish_plan(plan)
        if self.logger:
            self.logger.log("plan", plan)

    def _apply_fdi_changes(self, changes: list[dict[str, Any]]) -> None:
        for ch in changes:
            did = ch["drone_id"]
            self.store.set_sensor_state(did, ch["sensor"], ch["status"])
            log.info("FDI %s.%s → %s (%s, conf=%.2f)", did, ch["sensor"], ch["status"],
                     ch["fault_type_est"], ch["confidence"])
            if self.logger:
                self.logger.log("fdi", {"now": self.now(), **ch})
            self.outbox.publish_fdi(did, self.fdi.compact_state(did, self.now()))
            if self.coordinator is not None:
                self.coordinator.on_fdi(ch, self.now())

    def _log_event(self, kind: str, t: float | None, **data: Any) -> None:
        if self.logger:
            self.logger.log_event(kind, t, **data)

    def handle_status(self, drone_id: str, status: str) -> None:
        with self._lock:
            if self.store.set_status(drone_id, status):
                log.info("status %s = %s", drone_id, status)
                self._log_event("status", self.store.sim_time(), drone_id=drone_id, status=status)
                if status == "offline" and self.fdi is not None:
                    self._apply_fdi_changes(self.fdi.link_lost(drone_id, self.now()))


def run_dispatcher(cfg: dict[str, Any], duration_s: float | None, time_scale: float) -> None:
    """Live mode: MQTT, wall clock × time_scale (D-40), commands and publications via the broker."""
    with RunLogger(cfg) as run_logger:
        client = DispatcherMqttClient(cfg)
        disp = Dispatcher(cfg, run_logger, outbox=client, wall_clock=True, time_scale=time_scale)
        client.on_telemetry, client.on_status = disp.handle_telemetry, disp.handle_status
        client.start()
        log.info("logs in %s; FDI %s, coordination %s", run_logger.dir,
                 "enabled" if disp.fdi else "disabled", "enabled" if disp.coordinator else "disabled")
        period = cfg["dispatcher"]["summary_period_s"]
        tick = 1.0 / cfg["telemetry"]["rate_hz"]
        t_end = None if duration_s is None else time.monotonic() + duration_s
        next_summary = time.monotonic() + period
        try:
            while t_end is None or time.monotonic() < t_end:
                time.sleep(tick)
                disp.tick()
                if time.monotonic() >= next_summary:
                    next_summary += period
                    run_logger.flush()
                    for did, s in disp.store.summary().items():
                        bad = {k: v for k, v in s["sensors"].items() if v != "OK"}
                        log.info("%s %-7s t=%s rx=%d lost=%d mode=%s %s", did, s["status"], s["t"],
                                 s["rx"], s["lost"], s["mode"], bad or "")
                    if disp.coordinator:
                        log.info("coverage %.0f%%", 100 * disp.coordinator.coverage_fraction())
        except KeyboardInterrupt:
            pass
        finally:
            client.stop()


def main() -> None:
    ap = argparse.ArgumentParser(description="FDI-SAR dispatcher")
    ap.add_argument("--config", default=None)
    ap.add_argument("--duration", type=float, default=None, help="real seconds; by default until Ctrl+C")
    ap.add_argument("--time-scale", type=float, default=None, help="same as for swarm_sim (default from config)")
    ap.add_argument("--no-fdi", action="store_true", help="baseline without FDI")
    args = ap.parse_args()
    cfg = load_config(args.config)
    setup_logging(cfg)
    if args.no_fdi:
        cfg["fdi"]["enabled"] = False
    run_dispatcher(cfg, args.duration, args.time_scale or cfg["sim"]["time_scale"])


if __name__ == "__main__":
    main()
