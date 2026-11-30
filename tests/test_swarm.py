"""Stage 6: planning, reallocation and swarm coordination with FDI (§5.5, §6)."""
from __future__ import annotations

import logging
import math

import numpy as np
import pytest

from common.clock import SimClock
from dispatcher.main import Dispatcher
from dispatcher.swarm.planner import Grid, cell_path, lawnmower_allocation, path_length
from dispatcher.swarm.reallocation import reassign, steal_for
from drone_sim.swarm_sim import SimOutbox, SwarmSim

logging.getLogger("dispatcher").setLevel(logging.WARNING)


@pytest.fixture
def small(cfg):
    """Reduced area (300 × 300 m, 6 × 6 cells), so the mission tests are fast."""
    cfg["scenario"]["area_m"] = [300.0, 300.0]
    cfg["scenario"]["grid_cells"] = [6, 6]
    return cfg


# --- planning ---

def test_cell_path_covers_cell_completely(cfg):
    g = Grid(cfg)
    fov = cfg["scenario"]["thermal_fov_radius_m"]
    wps = cell_path(g, (2, 3), fov, 30.0)
    xs = sorted({w["x"] for w in wps})
    x0 = 2 * g.cell_w
    assert xs[0] - x0 <= fov and (x0 + g.cell_w) - xs[-1] <= fov
    assert all(b - a <= 2 * fov for a, b in zip(xs, xs[1:]))
    assert {w["y"] for w in wps} == {3 * g.cell_h, 4 * g.cell_h}
    assert all(w["z"] == 30.0 for w in wps)


def test_cell_path_starts_near_drone(cfg):
    g = Grid(cfg)
    wps = cell_path(g, (0, 0), 10.0, 30.0, start_near=(50.0, 50.0))
    assert (wps[0]["x"], wps[0]["y"]) == (pytest.approx(41.67, abs=0.01), 50.0)
    assert path_length(wps) == pytest.approx(3 * 50 + 2 * 50 / 3, abs=0.1)


def test_lawnmower_allocation_partitions_grid(cfg):
    g = Grid(cfg)
    alloc = lawnmower_allocation(g, ["D1", "D2", "D3"])
    cells = [c for cs in alloc.values() for c in cs]
    assert sorted(cells) == sorted(g.cells()) and len(set(cells)) == len(cells)
    assert {len(v) for v in alloc.values()} <= {33, 34}
    for cs in alloc.values():                     # contiguous bands (neighbors in the serpentine)
        assert all(abs(a[0] - b[0]) + abs(a[1] - b[1]) == 1 for a, b in zip(cs, cs[1:]))


def test_reassign_prefers_close_and_unloaded(cfg):
    g = Grid(cfg)
    queues = {"A": [], "B": [(0, 0)] * 5}
    pos = {"A": (475.0, 475.0), "B": (25.0, 25.0)}
    out = reassign([(0, 1)], queues, pos, g, cell_time_s=40.0, speed_mps=5.0)
    assert out == {(0, 1): "A"}                   # B is close but has 200 s of work
    out = reassign([(9, 9)], {"A": [], "B": []}, pos, g, 40.0, 5.0)
    assert out == {(9, 9): "A"}


def test_steal_for_newcomer():
    q = {"A": list(range(10)), "B": list(range(4)), "W": []}
    taken = steal_for("W", q)
    assert taken == [5, 6, 7, 8, 9] and q["A"] == [0, 1, 2, 3, 4]


# --- end-to-end missions (in-process, fast-forward) ---

def mission(cfg, faults=(), duration=700.0, n=4, fdi=True):
    cfg["fdi"]["enabled"] = fdi
    sim = SwarmSim(cfg, n, SimClock(cfg["sim"]["dt_s"], fast=True))
    sim.schedule_faults(list(faults))
    disp = Dispatcher(cfg, outbox=SimOutbox(sim))
    sim.sinks.append(disp.handle_telemetry)
    sim.run(duration)
    return sim, disp


def found(sim, disp, radius=15.0):
    conf = [c.xy for c in disp.coordinator.candidates if c.status == "confirmed"]
    hits = sum(any(math.dist((v.x, v.y), p) <= radius for p in conf) for v in sim.scenario.victims)
    return hits, len(conf)


def test_mission_without_faults(small):
    sim, disp = mission(small)
    c = disp.coordinator
    assert c.coverage_fraction() == 1.0
    assert all(a.done and a.retired is None for a in c.agents.values())
    assert found(sim, disp) == (len(sim.scenario.victims), len(sim.scenario.victims))
    assert all(st["status"] == "OK" for d in sim.drones for st in disp.fdi.state(d).values())


def test_thermal_fault_retires_drone_and_requeues_cells(small):
    sim, disp = mission(small, [{"drone_id": "D2", "sensor": "thermal", "type": "bias",
                                 "params": {"offset": 12}, "t_start": 100.0}])
    c = disp.coordinator
    assert c.agents["D2"].retired == "thermal"
    assert any(r.get("unverified") for r in c.coverage if r["drone_id"] == "D2")
    assert c.coverage_fraction() == 1.0
    hits, n_conf = found(sim, disp)
    assert hits == len(sim.scenario.victims) and n_conf == hits
    assert all(o[0] != "D2" or o[1] < 100.0 for cand in c.candidates for o in cand.obs if cand.status == "confirmed")


def test_baseline_without_fdi_is_fooled_by_thermal_bias(small):
    sim, disp = mission(small, [{"drone_id": "D2", "sensor": "thermal", "type": "bias",
                                 "params": {"offset": 12}, "t_start": 100.0}], fdi=False)
    c = disp.coordinator
    rejected = sum(cand.status == "rejected" for cand in c.candidates)
    assert rejected >= 5                          # confirmation drones sent for nothing
    assert c.coverage_fraction() < 1.0            # the mission is delayed


def test_link_loss_reallocates(small):
    sim, disp = mission(small, [{"drone_id": "D3", "sensor": "all", "type": "dropout", "t_start": 120.0}])
    c = disp.coordinator
    assert c.agents["D3"].retired == "link"
    assert c.coverage_fraction() == 1.0


def test_gps_fault_degraded_mode_completes_cells(small):
    """GPS bias: the drone continues DEGRADED on dead-reckoning; without FDI, the reported position
    is offset by 15 m and the current cell is never marked done."""
    fault = [{"drone_id": "D1", "sensor": "gps", "type": "bias", "params": {"offset": 15}, "t_start": 100.0}]
    sim, disp = mission(small, fault)
    c = disp.coordinator
    assert c.agents["D1"].degraded
    t_detect = disp.fdi.output("D1", "gps")["t_detect"]
    assert sum(r["drone_id"] == "D1" and r["t0"] > t_detect for r in c.coverage) >= 3
    # withdrawal for overly long dead-reckoning (§5.5) can only come after 500 s
    assert c.agents["D1"].retired in (None, "gps_dr_limit")
    assert c.coverage_fraction() == 1.0
    sim_b, disp_b = mission(small, fault, fdi=False)
    assert disp_b.coordinator.coverage_fraction() < 1.0


def test_two_critical_faults_retire(small):
    sim, disp = mission(small, [{"drone_id": "D4", "sensor": "gps", "type": "bias", "t_start": 100.0},
                                {"drone_id": "D4", "sensor": "baro", "type": "bias", "t_start": 100.0}], duration=400)
    a = disp.coordinator.agents["D4"]
    assert a.retired in ("gps+baro", "baro+gps")
    assert sim.drones["D4"].mode in ("RTB", "IDLE")


def test_mission_is_deterministic(small):
    _, d1 = mission(small, duration=300)
    _, d2 = mission(small, duration=300)
    assert d1.coordinator.plan(300.0) == d2.coordinator.plan(300.0)


@pytest.mark.parametrize("ftype,params,expected", [
    ("bias", {}, {"bias"}),
    ("stuck", {}, {"stuck"}),
    ("noise", {}, {"noise"}),
    ("scale", {}, {"bias", "scale"}),        # at nearly constant temperature: bias (D-42)
    ("drift", {"rate": 0.05}, {"drift", "bias"}),
])
def test_thermal_faults_detected_with_coverage(small, ftype, params, expected):
    sim, disp = mission(small, [{"drone_id": "D2", "sensor": "thermal", "type": ftype, "params": params,
                                 "t_start": 100.0}], duration=400)
    st = disp.fdi.output("D2", "thermal")
    assert st["status"] in ("FAULTY", "RECOVERING") and st["t_detect"] >= 100.0
    assert st["fault_type_est"] in expected
    others = {(d, s) for d in sim.drones for s, x in disp.fdi.state(d).items() if x["status"] != "OK" and d != "D2"}
    assert others == set()


def test_thermal_fault_does_not_decay_over_unmapped_ground(cfg):
    """Over ground no trusted drone has mapped yet, the thermal residual is unavailable. That is no evidence
    of recovery: a permanent fault must not go back to OK (the faulty camera would be trusted again), and the
    episode keeps its early onset, which decides how many cells are searched again.
    Full-size scenario (as 06a_thermal_bias): each drone's own lane leaves long stretches unmapped."""
    sim, disp = mission(cfg, [{"drone_id": "D2", "sensor": "thermal", "type": "bias", "params": {"offset": 5},
                               "t_start": 200.0}], duration=300, n=5)
    sm = disp.fdi.drones["D2"].sm["thermal"]
    states = [s for _, s in sm.history]
    assert "FAULTY" in states
    assert "OK" not in states[states.index("FAULTY"):]
    assert sm.t_onset is not None and sm.t_onset <= 210.0
    assert sm.fault_type == "bias"


def test_dashboard_renders_run(small, tmp_path):
    """The dashboard renders a run's state offline (plan + FDI), without the simulated ground truth."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from dispatcher.dashboard import DashboardState, load_run, render
    from dispatcher.logger import RunLogger

    sim = SwarmSim(small, 4, SimClock(small["sim"]["dt_s"], fast=True))
    sim.schedule_faults([{"drone_id": "D2", "sensor": "gps", "type": "bias", "t_start": 50.0}])
    with RunLogger(small, run_id="r", base_dir=tmp_path, streams={"plan", "fdi"}) as lg:
        disp = Dispatcher(small, lg, outbox=SimOutbox(sim))
        sim.sinks.append(disp.handle_telemetry)
        sim.run(120.0)
    st = DashboardState()
    load_run(st, tmp_path / "r", at=100.0)
    assert st.plan["t"] <= 100.0 and st.fdi["D2"]["gps"]["status"] == "FAULTY"
    fig, (a, b) = plt.subplots(1, 2)
    render(a, b, st, small)
    fig.savefig(tmp_path / "d.png")
    assert (tmp_path / "d.png").stat().st_size > 10_000


def test_long_gps_jump_recovers_after_dead_reckoning(small):
    """60 s GPS jump during the mission: on dead-reckoning the reference accumulates errors on turns;
    at the end of the step the reference re-anchors, GPS returns to OK and the drone is not withdrawn."""
    sim, disp = mission(small, [{"drone_id": "D1", "sensor": "gps", "type": "jump", "t_start": 100.0,
                                 "duration": 60.0}], duration=300)
    gps = [h[1] for h in disp.fdi.drones["D1"].sm["gps"].history]
    assert gps[:2] == ["SUSPECT", "FAULTY"] and gps[-1] == "OK"
    assert disp.fdi.output("D1", "gps")["status"] == "OK"
    assert disp.coordinator.agents["D1"].retired is None and not disp.coordinator.agents["D1"].degraded


# --- live mode (D-74, D-75) ---

def test_live_start_waits_for_mission_clock(small):
    """Live, the dispatcher's clock runs from its own start, so it may be far beyond
    start_delay_s when the drones arrive. Allocation must wait for the mission clock (t from
    telemetry), so it covers the whole swarm, not just the first drone heard."""
    sim = SwarmSim(small, 3, SimClock(small["sim"]["dt_s"], fast=True))
    msgs: list[dict] = []
    sim.sinks.append(msgs.append)
    while sim.clock.t < 1.0 - 1e-9:
        sim.step()
    disp = Dispatcher(small, wall_clock=True, time_scale=1e6)   # now ≫ start_delay_s
    disp.handle_telemetry(msgs[0])                               # D1, t = 0.5
    assert disp.now() > small["swarm"]["start_delay_s"] and not disp.coordinator.started
    for m in msgs[1:]:
        disp.handle_telemetry(m)
    agents = disp.coordinator.agents
    assert disp.coordinator.started and set(agents) == {"D1", "D2", "D3"}
    load = [len(a.queue) + (a.current is not None) for a in agents.values()]
    assert max(load) - min(load) <= 1                            # 36 cells, 12 each


def test_live_commands_apply_at_telemetry_boundary(cfg):
    """A command arriving in the middle of a telemetry period is applied only at the next
    boundary: `cmd_vel` in the message is valid over the whole interval, and the dispatcher's z_DR
    (integrated from vz) stays exact no matter when the command arrived."""
    sim = SwarmSim(cfg, 1, SimClock(cfg["sim"]["dt_s"], fast=True))
    msgs: list[dict] = []
    sim.sinks.append(msgs.append)
    for _ in range(2):                                           # t = 0.2: middle of the interval
        sim.step()
    sim.submit_cmd("D1", {"cmd": "set_target", "waypoints": [{"x": 0.0, "y": 0.0, "z": 30.0}]})
    sim.submit_cmd("D1", {"cmd": "set_mode", "mode": "SEARCH"})
    while sim.clock.t < 1.0 - 1e-9:
        sim.step()
    (m05, m10) = msgs
    assert m05["t"] == 0.5 and m05["cmd_vel"]["vz"] == 0.0 and m05["mode"] == "IDLE"
    assert m10["t"] == 1.0 and m10["cmd_vel"]["vz"] > 0.0
    climbed = sim.drones["D1"].truth.z
    assert climbed == pytest.approx(m10["cmd_vel"]["vz"] * 0.5, abs=1e-6)


def test_last_working_drone_retired_cells_go_to_idle_drones(small):
    """The situation found in the panel: D1 and D3 finished their cells and returned to base; D2,
    the last active one, is withdrawn (GPS on dead-reckoning too long). Its cells must go
    to a drone at base, otherwise a victim in them is never searched for (D-80)."""
    from dispatcher.swarm.coordinator import COVERED, Coordinator
    sent: list[tuple[str, dict]] = []
    co = Coordinator(small, lambda d, c: sent.append((d, c)))
    for d in ("D1", "D2", "D3"):
        co.register(d, 0.0)
    co.start(0.0)
    for d in ("D1", "D3"):                       # finished: empty queue, returned to base
        a = co.agents[d]
        for c in [a.current] + a.queue:
            co.cells[c] = COVERED
        a.queue, a.current, a.done = [], None, True
    left = [co.agents["D2"].current] + co.agents["D2"].queue
    sent.clear()
    co.retire("D2", "gps_dr_limit", 100.0)
    took = {c for d in ("D1", "D3") for c in [co.agents[d].current] + co.agents[d].queue if c is not None}
    assert took == set(left)
    assert all(not co.agents[d].done for d in ("D1", "D3"))
    assert any(c["cmd"] == "set_target" for d, c in sent if d in ("D1", "D3"))


def test_drone_rejoins_after_temporary_link_loss(small):
    """The situation found with the Wokwi node: a ~20 s interruption (tab paused, the public
    broker) withdrew the drone permanently. Once the link is back to OK, it rejoins the swarm (D-82)."""
    sim, disp = mission(small, [{"drone_id": "D3", "sensor": "all", "type": "dropout",
                                 "t_start": 120.0, "duration": 20.0}])
    c = disp.coordinator
    a = c.agents["D3"]
    assert a.retired is None
    assert disp.fdi.status("D3", "link") == "OK"
    assert any(r["drone_id"] == "D3" and r["t0"] > 140.0 for r in c.coverage)   # it worked after coming back
    assert c.coverage_fraction() == 1.0


def test_rejoin_refused_when_sensors_failed_meanwhile(small):
    from dispatcher.swarm.coordinator import Coordinator

    class Fdi:
        states = {"gps": "FAULTY", "baro": "FAULTY", "thermal": "OK"}
        def status(self, d, s): return self.states.get(s, "OK")
        def position(self, d): return None

    sent: list[tuple[str, dict]] = []
    co = Coordinator(small, lambda d, c: sent.append((d, c)), Fdi())
    for d in ("D1", "D2"):
        co.register(d, 0.0)
    co.start(0.0)
    co.retire("D2", "link", 10.0)
    sent.clear()
    co.on_fdi({"drone_id": "D2", "sensor": "link", "status": "OK"}, 40.0)
    assert co.agents["D2"].retired == "gps+baro"
    assert not any(d == "D2" and c["cmd"] == "set_target" for d, c in sent)


def test_lone_drone_resumes_mission_after_link_loss(small):
    """The situation found with a lone Wokwi node: its link dropped, it was withdrawn and nobody could take
    its cells; when the link came back it rejoined with 0 cells and stayed parked at base. The cells left
    behind must be handed back to it."""
    sim, disp = mission(small, [{"drone_id": "D1", "sensor": "all", "type": "dropout",
                                 "t_start": 60.0, "duration": 10.0}], n=1, duration=2000)
    c = disp.coordinator
    a = c.agents["D1"]
    assert a.retired is None and disp.fdi.status("D1", "link") == "OK"
    assert any(r["drone_id"] == "D1" and r["t0"] > 70.0 for r in c.coverage)   # it worked after coming back
    assert c.coverage_fraction() == 1.0


def test_lost_command_is_resent(small):
    """The situation found with the Wokwi node: withdrawn while disconnected, it never received
    `return_to_base` (clean MQTT session) and kept flying its old route, while the plan showed it returning.
    A drone whose reported mode keeps disagreeing with the commanded one gets the command again."""
    small["fdi"]["enabled"] = True
    sim = SwarmSim(small, 2, SimClock(small["sim"]["dt_s"], fast=True))
    lost = {"on": False}

    class LossyOutbox(SimOutbox):
        def send_cmd(self, drone_id, cmd):
            if not (lost["on"] and drone_id == "D1"):
                super().send_cmd(drone_id, cmd)

    events = []
    disp = Dispatcher(small, outbox=LossyOutbox(sim))
    disp.coordinator.log_event = lambda kind, t, **kw: events.append((kind, t, kw))
    sim.sinks.append(disp.handle_telemetry)
    sim.run(60.0)
    working = sim.drones["D1"].mode
    assert working in ("SEARCH", "CONFIRM")
    lost["on"] = True
    disp.coordinator.retire("D1", "link", 60.0)             # RTB lost in transit
    sim.run(62.0)
    lost["on"] = False
    assert sim.drones["D1"].mode == working                 # still on its old route
    sim.run(70.0)
    assert any(k == "cmd_resync" and kw["drone_id"] == "D1" for k, _, kw in events)
    assert sim.drones["D1"].mode == "RTB"
    sim.run(200.0)
    assert sim.drones["D1"].mode == "IDLE"                  # landed at base
    assert sum(k == "cmd_resync" for k, _, _ in events) == 1   # no repeated re-sends once it complies


def test_newcomer_starts_from_nearest_end_of_taken_cells(cfg):
    """The situation found with the Wokwi node: joining late at its base, it took over cells (1,8)…(1,0)
    in the donor's order and flew ~400 m straight over them to start at (1,8). The run it takes over is
    flown from the end nearest to it, so its first cell is next to the base."""
    import math as _m
    from dispatcher.swarm.coordinator import Coordinator
    sent: list[tuple[str, dict]] = []
    co = Coordinator(cfg, lambda d, c: sent.append((d, c)))
    for d in ("D1", "D2", "D3", "D4", "D5"):
        co.register(d, 0.0)
    co.start(0.0)
    co.register("W1", 30.0)
    w = co.agents["W1"]
    taken = [w.current] + w.queue
    assert len(taken) > 2
    base = co.base
    first, last = co.grid.center(taken[0]), co.grid.center(taken[-1])
    assert _m.dist(base, first) <= _m.dist(base, last)
    # still one contiguous run of the serpentine: consecutive cells are neighbours
    assert all(abs(a[0] - b[0]) + abs(a[1] - b[1]) == 1 for a, b in zip(taken, taken[1:]))


def test_lone_drone_thermal_repair_is_recognized(small):
    """The situation found with the lone Wokwi node: a thermal fault was confirmed, the drone withdrawn and
    all its readings removed from the thermal map; once repaired, the map had nothing to compare against, so
    the sensor stayed FAULTY and the drone parked at base for good. After the repair FDI must see the sensor
    healthy again and the drone must go back to work."""
    sim, disp = mission(small, [{"drone_id": "D1", "sensor": "thermal", "type": "bias", "params": {"offset": 5},
                                 "t_start": 150.0, "duration": 40.0}], n=1, duration=900)
    sm = disp.fdi.drones["D1"].sm["thermal"]
    states = [s for _, s in sm.history]
    assert "FAULTY" in states                                   # the fault was detected
    assert states[-1] == "OK"                                   # and the repair recognized
    a = disp.coordinator.agents["D1"]
    assert a.retired is None
    t_ok = sm.history[-1][0]
    assert any(r["drone_id"] == "D1" and r["t0"] >= t_ok for r in disp.coordinator.coverage)   # working again
