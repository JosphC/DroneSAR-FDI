"""Stage 2: VirtualDrone, SwarmSim and the simulation clock."""
from __future__ import annotations

import math
import time

import pytest

from common import messages
from common.clock import SimClock
from drone_sim.swarm_sim import SwarmSim


def _fly(drone, seconds, dt=0.1, t0=0.0):
    steps = round(seconds / dt)
    for k in range(1, steps + 1):
        drone.step(dt, t0 + k * dt)
    return t0 + steps * dt


def test_reaches_target_respecting_limits(cfg, make_drone):
    d = make_drone(start=(0.0, 0.0))
    d.handle_cmd({"cmd": "set_target", "x": 100.0, "y": 0.0})
    max_v, max_climb = cfg["swarm"]["max_speed_mps"], cfg["swarm"]["max_climb_mps"]
    for k in range(1, 401):
        d.step(0.1, k * 0.1)
        vx, vy, vz = d.cmd_vel
        assert math.hypot(vx, vy) <= max_v + 1e-9 and abs(vz) <= max_climb + 1e-9
    assert not d.waypoints
    assert d.truth.x == pytest.approx(100.0, abs=2.0)
    assert d.truth.z == pytest.approx(cfg["swarm"]["cruise_alt_m"], abs=1.0)


def test_waypoints_followed_in_order(make_drone):
    d = make_drone(start=(0.0, 0.0))
    d.handle_cmd({"cmd": "set_target", "waypoints": [{"x": 20, "y": 0}, {"x": 20, "y": 20}]})
    _fly(d, 16)                    # climbing to 30 m takes 15 s
    assert len(d.waypoints) == 1
    _fly(d, 20, t0=16)
    assert not d.waypoints
    assert (d.truth.x, d.truth.y) == pytest.approx((20.0, 20.0), abs=2.0)


def test_return_to_base_lands_and_idles(make_drone):
    d = make_drone(start=(10.0, 10.0))
    d.handle_cmd({"cmd": "set_target", "x": 60.0, "y": 10.0})
    t = _fly(d, 25)
    d.handle_cmd({"cmd": "return_to_base"})
    assert d.mode == "RTB"
    _fly(d, 40, t0=t)
    assert d.mode == "IDLE" and d.truth.z == 0.0
    assert (d.truth.x, d.truth.y) == pytest.approx((10.0, 10.0), abs=1.5)


def test_set_mode_validates(make_drone):
    d = make_drone()
    d.handle_cmd({"cmd": "set_mode", "mode": "SEARCH"})
    d.handle_cmd({"cmd": "set_mode", "mode": "BOGUS"})
    assert d.mode == "SEARCH"


def test_inject_and_clear_fault_via_cmd(make_drone):
    d = make_drone()
    d.t = 5.0
    d.handle_cmd({"cmd": "inject_fault", "sensor": "baro", "type": "bias", "params": {"offset": 7.0}})
    assert d.faults.faults[0].t_start == 5.0 and d.faults.faults[0].drone_id == "D1"
    d.handle_cmd({"cmd": "clear_fault", "sensor": "baro"})
    assert d.faults.faults == []


def test_telemetry_schema(make_drone):
    msg = make_drone().telemetry(0.5)
    messages.validate_telemetry(msg)
    assert set(msg["gps"]) == {"x", "y", "alt_m", "hdop", "sats"}
    assert set(msg["baro"]) == {"pressure_hpa", "alt_m"}
    assert set(msg["thermal"]) == {"t_max", "t_mean"}
    assert set(msg["cmd_vel"]) == {"vx", "vy", "vz"}
    assert msg["seq"] == 1 and msg["t"] == 0.5


def test_total_dropout_skips_message_but_advances_seq(make_drone):
    d = make_drone()
    d.handle_cmd({"cmd": "inject_fault", "sensor": "all", "type": "dropout", "t_start": 1.0, "duration": 1.0})
    seqs = [m["seq"] for m in (d.telemetry(k * 0.5) for k in range(6)) if m is not None]
    assert seqs == [1, 2, 5, 6]   # t=1.0 and t=1.5 are missing


def test_truth_snapshot_has_ground_truth(make_drone):
    snap = make_drone().truth_snapshot()
    assert {"x", "y", "z", "T_ground", "faults"} <= snap.keys()


# --- SwarmSim ---

def _run(cfg, n, seconds):
    sim = SwarmSim(cfg, n, SimClock(cfg["sim"]["dt_s"], fast=True))
    sim.demo_targets()
    out = []
    while sim.clock.t < seconds:
        out += sim.step()
    return sim, out


def test_swarm_telemetry_rate(cfg):
    sim, out = _run(cfg, 3, 10.0)
    per_drone = {d: [m for m in out if m["drone_id"] == d] for d in sim.drones}
    expected = round(10.0 * cfg["telemetry"]["rate_hz"])
    assert all(len(v) == expected for v in per_drone.values())
    assert [m["t"] for m in per_drone["D1"]][:2] == [0.5, 1.0]


def test_swarm_reproducible(cfg):
    _, a = _run(cfg, 3, 20.0)
    _, b = _run(cfg, 3, 20.0)
    assert a == b


def test_drone_seed_independent_of_swarm_size(cfg):
    _, a = _run(cfg, 2, 5.0)
    _, b = _run(cfg, 4, 5.0)
    # D1 crosses on a different lane (demo_targets depends on n), but the thermal/baro sensors
    # at t=0.5 (still on the ground, same position) must be identical.
    assert a[0]["baro"] == b[0]["baro"] and a[0]["drone_id"] == b[0]["drone_id"] == "D1"


def test_schedule_faults_from_scenario(cfg):
    sim = SwarmSim(cfg, 2, SimClock(0.1, fast=True))
    sim.schedule_faults([{"drone_id": "D2", "sensor": "gps", "type": "bias", "t_start": 1.0}])
    assert len(sim.drones["D2"].faults.faults) == 1 and not sim.drones["D1"].faults.faults


def test_fast_mode_30min_in_seconds(cfg):
    """§16.5: 30 simulated min with 5 drones must run in a few seconds."""
    t0 = time.perf_counter()
    _, out = _run(cfg, 5, 1800.0)
    assert len(out) == 5 * 1800 * cfg["telemetry"]["rate_hz"]
    assert time.perf_counter() - t0 < 30.0


def test_clock_fast_and_realtime():
    c = SimClock(0.1, fast=True)
    t0 = time.perf_counter()
    for _ in range(1000):
        c.tick()
    assert c.t == pytest.approx(100.0) and time.perf_counter() - t0 < 0.5

    rt = SimClock(0.1, fast=False, time_scale=10.0)
    t0 = time.perf_counter()
    for _ in range(10):            # 1 simulated s → 0.1 real s
        rt.tick()
    assert 0.08 <= time.perf_counter() - t0 < 0.5

    with pytest.raises(ValueError):
        SimClock(0.0)
