"""Stage 5: end-to-end FDI, in-process (SwarmSim → Dispatcher), fast-forward (§16.5).

The drones fly along lanes (`demo_targets`); the fault starts at t = 40 s on D2.
The thermal tests that need lawnmower coverage are in test_swarm.py (Stage 6).
"""
from __future__ import annotations

import logging

import pytest

from common.clock import SimClock
from dispatcher.main import Dispatcher
from drone_sim.swarm_sim import SwarmSim

logging.getLogger("dispatcher").setLevel(logging.WARNING)


def run_case(cfg, faults, duration, n=5, t_start=40.0):
    sim = SwarmSim(cfg, n, SimClock(cfg["sim"]["dt_s"], fast=True))
    sim.schedule_faults([{"drone_id": "D2", "t_start": t_start, **f} for f in faults])
    sim.demo_targets()
    disp = Dispatcher(cfg)
    events = []
    orig = disp._apply_fdi_changes
    disp._apply_fdi_changes = lambda ch: (events.extend(ch), orig(ch))
    sim.sinks.append(disp.handle_telemetry)
    sim.run(duration)
    return disp, events


def faulty(events, drone=None):
    return {(e["drone_id"], e["sensor"]) for e in events
            if e["status"] == "FAULTY" and (drone is None or e["drone_id"] == drone)}


def test_no_faults_no_alarms(cfg):
    disp, events = run_case(cfg, [], 600.0)
    assert faulty(events) == set()


@pytest.mark.parametrize("fault,sensor,ftype,max_delay", [
    (dict(sensor="gps", type="bias", params={"offset": 15}), "gps", "bias", 5.0),
    (dict(sensor="gps", type="jump"), "gps", "jump", 5.0),
    (dict(sensor="gps", type="drift"), "gps", "drift", 60.0),
    (dict(sensor="gps", type="stuck"), "gps", "stuck", 10.0),
    (dict(sensor="baro", type="bias"), "baro", "bias", 5.0),
    (dict(sensor="baro", type="drift", params={"rate_m_per_s": 0.05}), "baro", "drift", 30.0),
    (dict(sensor="baro", type="stuck"), "baro", "stuck", 10.0),
    (dict(sensor="baro", type="noise"), "baro", "noise", 5.0),
    (dict(sensor="baro", type="spike"), "baro", "spike", 15.0),
    (dict(sensor="thermal", type="stuck"), "thermal", "stuck", 10.0),
    (dict(sensor="thermal", type="dropout"), "thermal", "dropout", 5.0),
])
def test_single_fault_detected_isolated_classified(cfg, fault, sensor, ftype, max_delay):
    disp, events = run_case(cfg, [fault], 120.0)
    assert faulty(events) == {("D2", sensor)}
    st = disp.fdi.output("D2", sensor)
    assert st["status"] == "FAULTY" and st["fault_type_est"] == ftype
    assert 40.0 <= st["t_detect"] <= 40.0 + max_delay


def test_total_dropout_and_recovery(cfg):
    disp, events = run_case(cfg, [dict(sensor="all", type="dropout", duration=10)], 120.0)
    assert faulty(events) == {("D2", "link")}
    link = [e for e in events if e["sensor"] == "link"]
    assert [e["status"] for e in link] == ["FAULTY", "RECOVERING", "OK"]
    assert link[0]["t_detect"] <= 40.0 + 2.5
    assert disp.fdi.output("D2", "link")["status"] == "OK"


def test_gps_jump_and_return(cfg):
    """§11.3: 50 m jump for 20 s, then recovery → FAULTY, then OK after hysteresis."""
    disp, events = run_case(cfg, [dict(sensor="gps", type="jump", duration=20)], 120.0)
    gps = [e["status"] for e in events if e["sensor"] == "gps"]
    assert gps[:2] == ["SUSPECT", "FAULTY"] and gps[-2:] == ["RECOVERING", "OK"]


def test_two_faults_same_drone(cfg):
    disp, events = run_case(cfg, [dict(sensor="gps", type="bias"), dict(sensor="baro", type="bias")], 120.0)
    assert faulty(events) == {("D2", "gps"), ("D2", "baro")}


def test_faults_on_different_drones(cfg):
    sim_faults = [{"drone_id": "D1", "sensor": "baro", "type": "bias", "t_start": 40.0},
                  {"drone_id": "D4", "sensor": "gps", "type": "jump", "t_start": 50.0}]
    sim = SwarmSim(cfg, 5, SimClock(cfg["sim"]["dt_s"], fast=True))
    sim.schedule_faults(sim_faults)
    sim.demo_targets()
    disp = Dispatcher(cfg)
    sim.sinks.append(disp.handle_telemetry)
    sim.run(120.0)
    bad = {(d, s) for d in sim.drones for s in ("gps", "baro", "thermal", "link")
           if disp.fdi.output(d, s)["status"] != "OK"}
    assert bad == {("D1", "baro"), ("D4", "gps")}


def test_fdi_is_deterministic(cfg):
    _, a = run_case(cfg, [dict(sensor="baro", type="drift")], 100.0)
    _, b = run_case(cfg, [dict(sensor="baro", type="drift")], 100.0)
    assert a == b
