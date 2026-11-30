"""Swarm coordinator (§5.5, §6): executing the coverage mission and reacting to FDI.

  - initial lawnmower allocation; each drone receives cell after cell (set_target with waypoints);
  - a cell is done when the drone's estimated position reaches the end of the path;
  - GPS or baro FAULTY → DEGRADED (continues on dead-reckoning / commanded altitude);
  - thermal FAULTY → cells covered after the fault onset become unverified and go back
    into the queue; the drone's thermal observations after onset are ignored; the drone is withdrawn;
  - ≥ 2 critical sensors FAULTY, link lost or GPS on dead-reckoning for too long → withdrawal;
  - cells of withdrawn drones are redistributed (cost = load + distance);
  - hotspot seen by one drone → another drone (thermal OK) is sent to confirm it.
"""
from __future__ import annotations

import logging
import math
from dataclasses import dataclass, field
from typing import Any, Callable

from dispatcher.swarm.planner import Cell, Grid, cell_path, lawnmower_allocation, path_length
from dispatcher.swarm.reallocation import reassign, steal_for

log = logging.getLogger(__name__)

PENDING, ACTIVE, COVERED = "pending", "active", "covered"
CRITICAL = ("gps", "baro", "thermal")
BAD = ("FAULTY", "RECOVERING")


@dataclass
class Agent:
    drone_id: str
    queue: list[Cell] = field(default_factory=list)
    current: Cell | None = None
    path_end: tuple[float, float] | None = None
    cell_t0: float | None = None
    pos: tuple[float, float] | None = None
    mode: str = "IDLE"
    degraded: bool = False
    retired: str | None = None          # reason for withdrawal
    confirming: int | None = None       # id of the candidate to confirm
    done: bool = False                  # queue exhausted, returned to base
    gps_dr_since: float | None = None
    mismatch_since: float | None = None  # reported mode ≠ commanded mode since (lost command)
    last_resync: float | None = None


@dataclass
class Candidate:
    id: int
    obs: list[tuple[str, float, float, float, float]] = field(default_factory=list)  # (drone, t, x, y, t_max)
    status: str = "candidate"           # candidate | confirming | confirmed | rejected
    confirmer: str | None = None
    t_dispatch: float | None = None
    t_confirm: float | None = None

    threshold: float = 0.0

    @property
    def xy(self) -> tuple[float, float]:
        """Centroid of the observations, weighted by t_max: warmer readings are closer to the victim."""
        w = [max(o[4] - self.threshold, 0.0) + 0.1 for o in self.obs]
        return (sum(wi * o[2] for wi, o in zip(w, self.obs)) / sum(w),
                sum(wi * o[3] for wi, o in zip(w, self.obs)) / sum(w))

    @property
    def drones(self) -> set[str]:
        return {o[0] for o in self.obs}


class Coordinator:
    def __init__(self, cfg: dict[str, Any], send_cmd: Callable[[str, dict], None],
                 fdi=None, log_event: Callable[..., None] | None = None):
        self.cfg = cfg
        sw = cfg["swarm"]
        self.sw = sw
        self.send = send_cmd
        self.fdi = fdi
        self.log_event = log_event or (lambda kind, t, **kw: None)
        self.grid = Grid(cfg)
        self.fov = cfg["scenario"]["thermal_fov_radius_m"]
        self.z = sw["cruise_alt_m"]
        self.speed = sw["max_speed_mps"]
        self.cell_time = path_length(cell_path(self.grid, (0, 0), self.fov, self.z)) / self.speed
        self.base = tuple(sw["base_xy_m"])
        self.agents: dict[str, Agent] = {}
        self.cells: dict[Cell, str] = {c: PENDING for c in self.grid.cells()}
        self.coverage: list[dict[str, Any]] = []      # (cell, drone, t0, t1)
        self.candidates: list[Candidate] = []
        self.started = False
        self.dirty = True

    # --- lifecycle ---
    def register(self, drone_id: str, now: float) -> None:
        if drone_id in self.agents:
            return
        self.agents[drone_id] = Agent(drone_id)
        self.log_event("agent_join", now, drone_id=drone_id)
        if self.started:
            a = self.agents[drone_id]
            a.queue = self._take_over(a)
            self._adopt_orphans(now)
            if a.current is None:
                self._next_cell(a, now)

    def _queues(self) -> dict[str, list[Cell]]:
        return {d: a.queue for d, a in self.agents.items() if self._available(a)}

    def _available(self, a: Agent) -> bool:
        return a.retired is None and not a.done

    def start(self, now: float) -> None:
        ids = sorted(self.agents)
        for d, cells in lawnmower_allocation(self.grid, ids).items():
            self.agents[d].queue = list(cells)
        self.started = True
        self.log_event("plan_start", now, allocation={d: len(a.queue) for d, a in self.agents.items()})
        for a in self.agents.values():
            self._next_cell(a, now)

    # --- commands ---
    def _set_mode(self, a: Agent, mode: str) -> None:
        if a.mode != mode:
            a.mode = mode
            self.send(a.drone_id, {"cmd": "set_mode", "mode": mode})

    def _work_mode(self, a: Agent) -> str:
        return "DEGRADED" if a.degraded else "SEARCH"

    def _next_cell(self, a: Agent, now: float) -> None:
        if not self._available(a) or a.confirming is not None:
            return
        while a.queue and self.cells[a.queue[0]] == COVERED:
            a.queue.pop(0)
        if not a.queue:
            a.current = a.path_end = None
            a.done = True
            self._set_mode(a, "RTB")
            self.send(a.drone_id, {"cmd": "return_to_base"})
            self.log_event("agent_done", now, drone_id=a.drone_id)
            return
        c = a.queue.pop(0)
        wps = cell_path(self.grid, c, self.fov, self.z, a.pos)
        a.current, a.path_end, a.cell_t0 = c, (wps[-1]["x"], wps[-1]["y"]), now
        self.cells[c] = ACTIVE
        self._set_mode(a, self._work_mode(a))
        self.send(a.drone_id, {"cmd": "set_target", "waypoints": wps})
        self.dirty = True

    def _release_current(self, a: Agent) -> list[Cell]:
        out = []
        if a.current is not None:
            if self.cells[a.current] == ACTIVE:
                self.cells[a.current] = PENDING
            out.append(a.current)
        a.current = a.path_end = None
        return out

    def retire(self, drone_id: str, reason: str, now: float) -> None:
        a = self.agents.get(drone_id)
        if a is None or a.retired is not None:
            return
        cells = self._release_current(a) + [c for c in a.queue if self.cells[c] != COVERED]
        a.queue = []
        a.retired = reason
        if a.confirming is not None:
            self._abandon_confirmation(self.candidates[a.confirming], now)
        self._set_mode(a, "RTB")
        self.send(drone_id, {"cmd": "return_to_base"})
        moved = self._redistribute(cells, now)
        self.log_event("agent_retired", now, drone_id=drone_id, reason=reason, reassigned=moved)
        log.info("swarm: %s withdrawn (%s), %d cells redistributed", drone_id, reason, len(cells))

    def _rejoin(self, a: Agent, now: float) -> None:
        """A withdrawn drone rejoins the swarm once the reason no longer holds: the link is OK again (after
        hysteresis), or the sensor that failed has been repaired and is seen healthy again. Otherwise a short
        interruption (e.g. the Wokwi board paused or the public broker disconnecting it) or a repaired sensor
        would remove it from the mission for good (D-82)."""
        bad = [s for s in CRITICAL if self.fdi is not None and self.fdi.status(a.drone_id, s) in BAD]
        thermal_bad = self.fdi is not None and self.fdi.status(a.drone_id, "thermal") == "FAULTY"
        if thermal_bad or len(bad) >= 2:
            # it has lost its sensors in the meantime: stays withdrawn, but with the real reason
            a.retired = "+".join(bad) if not thermal_bad else "thermal"
            self.log_event("agent_rejoin_refused", now, drone_id=a.drone_id, reason=a.retired)
            return
        was = a.retired
        a.retired = None
        a.done = False
        a.degraded = bool(set(bad) & {"gps", "baro"})
        a.gps_dr_since = now if "gps" in bad else None
        a.queue = self._take_over(a)
        self._adopt_orphans(now)
        self.log_event("agent_rejoined", now, drone_id=a.drone_id, cells=len(a.queue) + (a.current is not None),
                       was=was)
        log.info("swarm: %s back in the mission after %s (%d cells taken over)", a.drone_id, was,
                 len(a.queue) + (a.current is not None))
        if a.current is None:
            self._next_cell(a, now)
        self.dirty = True

    def _take_over(self, a: Agent) -> list[Cell]:
        """Cells for a newcomer or a returning drone: the final half of the longest queue, a contiguous run
        of the serpentine. It is flown from the end nearest to the drone: taken in the donor's order, the
        Wokwi node flew ~400 m straight over its own cells (1,0)…(1,7) to start at (1,8) on the far side."""
        cells = steal_for(a.drone_id, self._queues())
        pos = a.pos or self.base
        if len(cells) > 1 and math.dist(pos, self.grid.center(cells[-1])) < math.dist(pos, self.grid.center(cells[0])):
            cells.reverse()
        return cells

    def _orphans(self) -> list[Cell]:
        """Pending cells in nobody's queue: left behind when a drone was withdrawn while no other drone
        could take them (e.g. a lone Wokwi node losing its link, or every drone withdrawn at once)."""
        held = {c for a in self.agents.values() for c in a.queue} | \
               {a.current for a in self.agents.values() if a.current is not None}
        return [c for c, st in self.cells.items() if st == PENDING and c not in held]

    def _adopt_orphans(self, now: float) -> None:
        orphans = self._orphans()
        if orphans:
            moved = self._redistribute(orphans, now)
            self.log_event("orphans_adopted", now, reassigned=moved)

    def _redistribute(self, cells: list[Cell], now: float) -> dict[str, str]:
        # Drones that have finished their queue (returned to base) also receive cells: otherwise, if
        # the last active drone is withdrawn, its cells stay unsearched forever (D-80).
        queues = {d: a.queue for d, a in self.agents.items() if a.retired is None}
        self.dirty = True
        if not queues or not cells:
            return {}
        positions = {d: (self.agents[d].pos or self.base) for d in queues}
        assigned = reassign(cells, queues, positions, self.grid, self.cell_time, self.speed)
        for d in set(assigned.values()):
            a = self.agents[d]
            if a.current is None:
                a.done = False
                self._next_cell(a, now)
        self.dirty = True
        return {f"{c[0]},{c[1]}": d for c, d in assigned.items()}

    # --- inputs ---
    def update(self, msg: dict[str, Any], now: float) -> None:
        did = msg["drone_id"]
        self.register(did, now)
        if not self.started:
            # Start is measured on the mission clock (t from telemetry), not on `now`: live, `now`
            # runs from the dispatcher's start, which may precede the swarm by any amount; otherwise
            # allocation would start at the first message, with only the first drone (D-74).
            if msg["t"] >= self.sw["start_delay_s"]:
                self.start(now)
            else:
                return
        a = self.agents[did]
        pos = self.fdi.position(did) if self.fdi else None
        if pos is None and msg["gps"]["x"] is not None:
            pos = (msg["gps"]["x"], msg["gps"]["y"])
        a.pos = pos or a.pos
        if a.pos is None:
            return
        self._reconcile(a, msg.get("mode"), now)
        if a.current is not None and a.path_end is not None and \
                math.dist(a.pos, a.path_end) <= self.sw["cell_done_tol_m"]:
            self._complete_cell(a, now)
        self._observe_thermal(a, msg, now)

    def _reconcile(self, a: Agent, reported: str | None, now: float) -> None:
        """Re-sends the last command when the drone's reported mode keeps disagreeing with it.

        A command sent while the drone is disconnected is lost: the Wokwi board reconnects with a
        clean MQTT session and subscribes to its commands only after announcing `online`. Withdrawn
        meanwhile, it kept flying its old route while the plan showed it returning to base."""
        expected = a.mode
        if reported is None or reported == expected or (expected == "RTB" and reported == "IDLE") \
                or a.confirming is not None:
            a.mismatch_since = None
            return
        wait = self.sw.get("cmd_resync_s", 3.0)
        if a.mismatch_since is None:
            a.mismatch_since = now
        if now - a.mismatch_since < wait or (a.last_resync is not None and now - a.last_resync < wait):
            return
        if expected == "RTB":
            self.send(a.drone_id, {"cmd": "set_mode", "mode": "RTB"})
            self.send(a.drone_id, {"cmd": "return_to_base"})
        elif a.current is not None:
            self.send(a.drone_id, {"cmd": "set_mode", "mode": expected})
            self.send(a.drone_id, {"cmd": "set_target",
                                   "waypoints": cell_path(self.grid, a.current, self.fov, self.z, a.pos)})
        else:
            return
        a.last_resync = now
        self.log_event("cmd_resync", now, drone_id=a.drone_id, expected=expected, reported=reported)
        log.info("swarm: %s reports %s instead of %s → command re-sent", a.drone_id, reported, expected)

    def _complete_cell(self, a: Agent, now: float) -> None:
        c = a.current
        self.cells[c] = COVERED
        self.coverage.append({"cell": c, "drone_id": a.drone_id, "t0": a.cell_t0, "t1": now})
        self.log_event("cell_covered", now, drone_id=a.drone_id, cell=list(c), t0=a.cell_t0)
        a.current = a.path_end = None
        self.dirty = True
        self._next_cell(a, now)

    def _thermal_usable(self, did: str) -> bool:
        return self.fdi is None or self.fdi.status(did, "thermal") not in BAD

    def _observe_thermal(self, a: Agent, msg: dict[str, Any], now: float) -> None:
        t_max = msg["thermal"]["t_max"]
        if t_max is None or t_max < self.sw["victim_threshold_c"] or not self._thermal_usable(a.drone_id):
            return
        x, y = a.pos
        r = self.sw["victim_cluster_radius_m"]
        cand = next((c for c in self.candidates if c.status != "rejected" and math.dist(c.xy, (x, y)) <= r), None)
        if cand is None:
            cand = Candidate(len(self.candidates), threshold=self.sw["victim_threshold_c"])
            self.candidates.append(cand)
            self.log_event("victim_candidate", now, id=cand.id, drone_id=a.drone_id, x=x, y=y, t_max=t_max)
        if cand.status == "confirmed":
            return
        cand.obs.append((a.drone_id, now, x, y, t_max))
        if len(cand.drones) >= self.sw["victim_confirm_min_drones"]:
            self._confirm(cand, now)

    def _confirm(self, cand: Candidate, now: float) -> None:
        cand.status, cand.t_confirm = "confirmed", now
        x, y = cand.xy
        self.log_event("victim_confirmed", now, id=cand.id, x=x, y=y, drones=sorted(cand.drones))
        log.info("swarm: victim #%d confirmed at (%.0f, %.0f) by %s", cand.id, x, y, sorted(cand.drones))
        if cand.confirmer:
            self._release_confirmer(cand)
        self.dirty = True

    def _release_confirmer(self, cand: Candidate) -> None:
        a = self.agents.get(cand.confirmer)
        cand.confirmer = None
        if a is not None and a.confirming == cand.id:
            a.confirming = None
            if self._available(a):
                self._next_cell(a, cand.t_confirm or 0.0)

    def _abandon_confirmation(self, cand: Candidate, now: float) -> None:
        a = self.agents.get(cand.confirmer) if cand.confirmer else None
        if a is not None:
            a.confirming = None
        cand.confirmer, cand.status = None, "candidate"

    def on_fdi(self, change: dict[str, Any], now: float) -> None:
        did, sensor, status = change["drone_id"], change["sensor"], change["status"]
        a = self.agents.get(did)
        if a is None:
            return
        if sensor == "link":
            if status == "FAULTY":
                self.retire(did, "link", now)
                return
        elif sensor == "thermal" and status == "FAULTY":
            # a drift starts before the detected onset: margin = the classification window
            self._invalidate_thermal(did, change["t_onset"] - self.cfg["fdi"]["classify"]["lookback_s"], now)
            self.retire(did, "thermal", now)
            return
        else:
            bad = [s for s in CRITICAL if self.fdi.status(did, s) in BAD]
            if len(bad) >= 2:
                self.retire(did, "+".join(bad), now)
                return
            if a.retired is None:
                a.degraded = bool(set(bad) & {"gps", "baro"})
                a.gps_dr_since = (a.gps_dr_since or now) if "gps" in bad else None
                if a.current is not None:
                    self._set_mode(a, self._work_mode(a))
        if status == "OK" and a.retired is not None and self._withdrawal_resolved(a):
            self._rejoin(a, now)

    def _withdrawal_resolved(self, a: Agent) -> bool:
        """The reason a drone was withdrawn no longer holds (e.g. a sensor repaired and seen healthy
        again by FDI, after hysteresis). Before, only a link loss could end: a drone withdrawn for a
        sensor stayed parked at base for the rest of the mission even once repaired."""
        st = (lambda s: self.fdi.status(a.drone_id, s)) if self.fdi is not None else (lambda s: "OK")
        if st("link") != "OK":
            return False
        reason = a.retired or ""
        if reason == "thermal":
            return st("thermal") == "OK"
        if reason == "gps_dr_limit":
            return st("gps") == "OK"
        if "+" in reason:
            return sum(st(s) in BAD for s in CRITICAL) < 2
        return reason == "link"

    def _invalidate_thermal(self, did: str, t_onset: float, now: float) -> None:
        """§6: cells covered by the drone after the thermal fault onset become unverified."""
        requeue = []
        for rec in self.coverage:
            if rec["drone_id"] == did and rec["t1"] >= t_onset and not rec.get("unverified"):
                rec["unverified"] = True
                self.cells[rec["cell"]] = PENDING
                requeue.append(rec["cell"])
        for cand in self.candidates:
            if cand.status in ("candidate", "confirming"):
                cand.obs = [o for o in cand.obs if not (o[0] == did and o[1] >= t_onset)]
                if not cand.obs:
                    if cand.confirmer:
                        self._abandon_confirmation(cand, now)
                    cand.status = "rejected"
        if requeue:
            moved = self._redistribute(requeue, now)
            self.log_event("cells_unverified", now, drone_id=did, t_onset=t_onset, cells=[list(c) for c in requeue],
                           reassigned=moved)

    def tick(self, now: float) -> None:
        if not self.started:
            return
        # withdraw if dead-reckoning lasts too long (§5.5)
        max_dr_s = self.cfg["fdi"]["gps_max_dr_error_m"] / self.cfg["fdi"]["dr_error_growth_mps"]
        for a in list(self.agents.values()):
            if a.retired is None and a.gps_dr_since is not None and now - a.gps_dr_since > max_dr_s:
                self.retire(a.drone_id, "gps_dr_limit", now)
        for cand in self.candidates:
            if cand.status == "candidate" and cand.obs and now - cand.obs[-1][1] >= self.sw["victim_dispatch_delay_s"]:
                self._dispatch_confirmer(cand, now)
            elif cand.status == "confirming" and now - cand.t_dispatch > self.sw["victim_confirm_timeout_s"]:
                cand.status = "rejected"
                self.log_event("victim_rejected", now, id=cand.id)
                cand.t_confirm = now
                self._release_confirmer(cand)

    def _dispatch_confirmer(self, cand: Candidate, now: float) -> None:
        x, y = cand.xy
        pool = [a for a in self.agents.values() if a.retired is None and a.confirming is None
                and a.drone_id not in cand.drones and self._thermal_usable(a.drone_id) and a.pos is not None]
        if not pool:
            # No other drone with a usable thermal sensor in the swarm (not just busy): confirm via
            # persistence of a single drone's observations. Otherwise wait for a free drone.
            others = [a for a in self.agents.values() if a.retired is None and a.drone_id not in cand.drones
                      and self._thermal_usable(a.drone_id)]
            span = cand.obs[-1][1] - cand.obs[0][1]
            if not others and span >= self.sw["victim_confirm_persist_s"]:
                self._confirm(cand, now)
            return
        a = min(pool, key=lambda ag: (math.dist(ag.pos, (x, y)), ag.drone_id))
        if a.current is not None:                        # the current cell is resumed later
            a.queue.insert(0, a.current)
            self._release_current(a)
        a.confirming, cand.confirmer, cand.status, cand.t_dispatch = cand.id, a.drone_id, "confirming", now
        self._set_mode(a, "CONFIRM")
        # square of ±h around the centroid: with FOV r it covers ±(h + r) if the estimate is offset
        h = self.sw["victim_search_half_m"]
        pattern = [(0, 0), (-h, -h), (h, -h), (h, h), (-h, h), (-h, -h), (0, 0)]
        self.send(a.drone_id, {"cmd": "set_target", "waypoints": [
            {"x": round(x + dx, 2), "y": round(y + dy, 2), "z": self.z} for dx, dy in pattern]})
        self.log_event("victim_dispatch", now, id=cand.id, drone_id=a.drone_id, x=x, y=y)
        self.dirty = True

    # --- outputs ---
    def coverage_fraction(self) -> float:
        return sum(s == COVERED for s in self.cells.values()) / len(self.cells)

    def plan(self, now: float) -> dict[str, Any]:
        code = {PENDING: ".", ACTIVE: "a", COVERED: "#"}
        rows = ["".join(code[self.cells[(i, j)]] for i in range(self.grid.nx))
                for j in range(self.grid.ny - 1, -1, -1)]
        return {
            "t": now,
            "coverage": round(self.coverage_fraction(), 4),
            "grid": rows,
            "agents": {d: {"mode": a.mode, "cell": list(a.current) if a.current else None, "queue": len(a.queue),
                           "retired": a.retired, "done": a.done, "pos": [round(v, 1) for v in a.pos] if a.pos else None}
                       for d, a in sorted(self.agents.items())},
            "victims": [{"id": c.id, "x": round(c.xy[0], 1), "y": round(c.xy[1], 1), "status": c.status,
                         "drones": sorted(c.drones), "t_confirm": c.t_confirm}
                        for c in self.candidates if c.obs],
        }
