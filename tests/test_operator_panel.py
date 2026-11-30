"""The operator panel (D-77): victims placed during the run, the pass witness and the explanations."""
from __future__ import annotations

import json

import pytest

from common.clock import SimClock
from common.topics import Topics
from drone_sim.swarm_sim import SwarmSim
from operator_panel.state import PanelState, explain_victims, fault_params


def fly_over(cfg, faults=(), victim=(80.0, 0.0), until=(140.0, 0.0), duration=60.0):
    """A single drone flies from base, at 30 m, over a victim placed by the operator."""
    sim = SwarmSim(cfg, 1, SimClock(cfg["sim"]["dt_s"], fast=True))
    sim.scenario.victims = []
    sim.enable_watch()
    sim.submit_victim_cmd({"cmd": "add", "x": victim[0], "y": victim[1], "temp_c": 35.0})
    sim.submit_cmd("D1", {"cmd": "set_target", "waypoints": [{"x": 0.0, "y": 0.0, "z": 30.0},
                                                             {"x": until[0], "y": until[1], "z": 30.0}]})
    sim.submit_cmd("D1", {"cmd": "set_mode", "mode": "SEARCH"})
    for f in faults:
        sim.submit_cmd("D1", {"cmd": "inject_fault", **f})
    while sim.clock.t < duration:
        sim.step()
    (v,) = sim.truth()["victims"]
    return sim, v


def test_operator_victims_change_the_thermal_field(cfg):
    sim = SwarmSim(cfg, 1, SimClock(cfg["sim"]["dt_s"], fast=True))
    sc = sim.scenario
    before = sc.temperature_at(200.0, 300.0)
    sim.submit_victim_cmd({"cmd": "add", "x": 200.0, "y": 300.0, "temp_c": 36.0})
    sim.step()
    v = sc.victims[-1]
    assert v.id == cfg["scenario"]["n_victims"] and sc.temperature_at(200.0, 300.0) == pytest.approx(36.0)
    sim.submit_victim_cmd({"cmd": "remove", "id": v.id})
    for _ in range(sim.steps_per_tx):
        sim.step()
    assert all(x.id != v.id for x in sc.victims) and sc.temperature_at(200.0, 300.0) == pytest.approx(before)


def test_healthy_camera_sees_victim(cfg):
    _, v = fly_over(cfg)
    (p,) = v["passes"]
    assert p["seen"] and p["max_reported"] >= cfg["swarm"]["victim_threshold_c"] and p["min_dist"] < 2.0
    assert v["first_seen"]["drone_id"] == "D1"


def test_stuck_camera_passes_over_victim_without_seeing_it(cfg):
    _, v = fly_over(cfg, faults=[{"sensor": "thermal", "type": "stuck"}])
    (p,) = v["passes"]
    assert not p["seen"] and p["faults"] == ["stuck"] and p["t_out"] is not None
    assert p["max_reported"] < cfg["swarm"]["victim_threshold_c"] and v["first_seen"] is None


def test_victim_outside_camera_circle_has_no_pass(cfg):
    _, v = fly_over(cfg, victim=(80.0, 14.0))          # 14 m from the path: outside the 10 m circle
    assert v["passes"] == []


def test_explanations():
    truth = {"t": 100.0, "threshold_c": 26.0, "fov_m": 10.0, "victims": [
        {"id": 0, "x": 100.0, "y": 100.0, "passes": []},
        {"id": 1, "x": 200.0, "y": 200.0, "passes": [
            {"drone_id": "D2", "t_in": 50, "t_out": 52, "min_dist": 3.2, "max_reported": 19.5,
             "samples": 4, "no_data": 0, "faults": ["stuck"], "seen": False}]},
        {"id": 2, "x": 300.0, "y": 300.0, "passes": [
            {"drone_id": "D1", "t_in": 60, "t_out": 62, "min_dist": 1.0, "max_reported": 33.0,
             "samples": 4, "no_data": 0, "faults": [], "seen": True}]},
        {"id": 3, "x": 400.0, "y": 100.0, "passes": [
            {"drone_id": "D3", "t_in": 70, "t_out": 72, "min_dist": 2.0, "max_reported": 34.0,
             "samples": 4, "no_data": 0, "faults": [], "seen": True}]},
        {"id": 4, "x": 50.0, "y": 400.0, "passes": [
            {"drone_id": "D4", "t_in": 80, "t_out": None, "min_dist": 2.0, "max_reported": 31.0,
             "samples": 2, "no_data": 0, "faults": ["bias"], "seen": True}]},
    ]}
    plan = {"victims": [{"id": 0, "x": 301.0, "y": 299.0, "status": "confirmed", "drones": ["D1", "D5"], "t_confirm": 70.0},
                        {"id": 1, "x": 250.0, "y": 50.0, "status": "candidate", "drones": ["D4"], "t_confirm": None}]}
    fdi = {"D2": {"thermal": {"status": "FAULTY"}}, "D3": {"thermal": {"status": "OK"}},
           "D4": {"thermal": {"status": "FAULTY"}}}
    victims, false_alarms = explain_victims(truth, plan, fdi)
    st = {v["id"]: v["status"] for v in victims}
    assert st == {0: "nevazuta", 1: "ratata", 2: "gasita", 3: "verificare", 4: "ignorata"}
    text = {v["id"]: v["text"] for v in victims}
    assert "D2 passed 3.2 m" in text[1] and "stuck" in text[1] and "searched again" in text[1]
    assert "D1 and D5" in text[2]
    assert len(false_alarms) == 1 and "D4" in false_alarms[0]["text"]


def test_panel_state_logs_fdi_and_victim_changes(cfg):
    tp = Topics("p")
    st = PanelState(cfg, tp)
    truth = {"t": 10.0, "threshold_c": 26.0, "fov_m": 10.0, "drones": {"D1": {"x": 1, "y": 2, "z": 30, "faults": []}},
             "victims": [{"id": 0, "x": 5.0, "y": 5.0, "passes": [
                 {"drone_id": "D1", "t_in": 9, "t_out": 10, "min_dist": 1.0, "max_reported": 18.0,
                  "samples": 2, "no_data": 0, "faults": ["stuck"], "seen": False}]}]}
    st.on_message(tp.sim_truth(), json.dumps(truth).encode())
    st.on_message(tp.fdi_state("D1"), json.dumps({"thermal": {"status": "FAULTY", "type": "stuck"}}).encode())
    st.on_message(tp.telemetry("D1"), json.dumps({"mode": "SEARCH", "gps": {"x": 1.5, "y": 2.0},
                                                  "thermal": {"t_max": 18.0}}).encode())
    snap = st.snapshot()
    assert snap["drones"]["D1"]["fdi"]["thermal"] == "FAULTY" and snap["drones"]["D1"]["mode"] == "SEARCH"
    kinds = [e["kind"] for e in snap["events"]]
    assert "fdi-faulty" in kinds and "victim-ratata" in kinds


def test_fault_params_cover_form(cfg):
    p = fault_params(cfg)
    assert p["thermal"]["bias"]["default"] == cfg["faults"]["bias_default"]["thermal"]
    assert p["gps"]["jump"]["name"] == "offset" and p["baro"]["drift"]["name"] == "rate"


# --- the "MQTT Packets" tab, sensor history, starting the simulation (D-79) ---

def test_packet_log_categorizes_filters_and_summarizes(cfg):
    from operator_panel.live import PacketLog
    sim = SwarmSim(cfg, 1, SimClock(cfg["sim"]["dt_s"], fast=True))
    msgs: list[dict] = []
    sim.sinks.append(msgs.append)
    for _ in range(sim.steps_per_tx):
        sim.step()
    log = PacketLog("p")
    log.add("p/drone/D1/telemetry", json.dumps(msgs[0]).encode())
    log.add("p/drone/D1/cmd", b'{"cmd":"set_mode","mode":"SEARCH"}')
    log.add("p/fdi/D1/state", b'{"gps":{"status":"OK"},"thermal":{"status":"FAULTY","type":"stuck"}}', retained=True)
    log.add("p/sim/victim", b'{"cmd":"add","x":1,"y":2}')
    log.add("p/drone/D1/status", b"online")
    got = log.since(0)["packets"]
    assert [p["cat"] for p in got] == ["telemetry", "cmd", "fdi", "operator", "status"]
    assert got[0]["drone"] == "D1" and "GPS" in got[0]["summary"] and "seq=1" in got[0]["summary"]
    assert got[1]["summary"] == "set_mode → SEARCH" and got[2]["summary"] == "thermal FAULTY (stuck)" and got[2]["retained"]
    assert [p["cat"] for p in log.since(2, {"fdi", "status"})["packets"]] == ["fdi", "status"]
    assert log.since(0, None, "D1")["packets"][-1]["cat"] == "status" and log.since(5)["packets"] == []


def test_sensor_history_pairs_reports_with_truth(cfg):
    from operator_panel.live import SensorHistory
    sim = SwarmSim(cfg, 1, SimClock(cfg["sim"]["dt_s"], fast=True))
    h = SensorHistory()
    sim.sinks.append(lambda m: h.telemetry(m["drone_id"], m))
    for _ in range(4 * sim.steps_per_tx):
        sim.step()
        if sim.clock.step % sim.steps_per_tx == 0:
            h.truth(sim.truth())
    pts = h.get("D1")
    assert [p["t"] for p in pts] == [0.5, 1.0, 1.5, 2.0]
    assert all(p["baro_alt"] is not None and p["gps_err"] is not None for p in pts)


def test_runner_rejects_unknown_scenarios_and_speeds(cfg):
    from operator_panel.runner import ProcessLog, SimRunner, list_scenarios
    r = SimRunner(cfg, ProcessLog())
    with pytest.raises(ValueError):
        r.start(5, 5, True, "../../config")
    with pytest.raises(ValueError):
        r.start(5, 3, True, None)
    assert not r.procs and not r.running()
    ids = [s["id"] for s in list_scenarios()]
    assert "06c_thermal_stuck" in ids and not any(i.startswith("11_") for i in ids)


def test_runner_rejects_too_few_drones_for_the_scenario(cfg):
    """08_multi_drone has a fault on D5: with 4 drones the simulator crashed (KeyError: 'D5')."""
    from operator_panel.runner import ProcessLog, SimRunner, list_scenarios
    need = {s["id"]: s["min_drones"] for s in list_scenarios()}
    assert need["08_multi_drone"] == 5 and need["01_no_faults"] == 0
    r = SimRunner(cfg, ProcessLog())
    with pytest.raises(ValueError, match="at least 5"):
        r.start(4, 5, True, "08_multi_drone")
    assert not r.procs and not r.running()


def test_swarm_rejects_fault_on_missing_drone(cfg):
    from drone_sim.swarm_sim import SwarmSim
    sim = SwarmSim(cfg, 2)
    with pytest.raises(ValueError, match="D5"):
        sim.schedule_faults([{"drone_id": "D5", "sensor": "baro", "type": "bias", "t_start": 10}])


def test_public_broker_forces_real_time_speed(cfg):
    """At 5× on the public broker, W1's (real-time) messages exceeded the dispatcher's link
    timeout: W1 stayed at base, with the link FAULTY (D-83)."""
    from operator_panel.server import Panel
    panel = Panel(cfg, mode="public")
    started = {}
    panel.broker_ok = lambda: True
    panel.runner.start = lambda **kw: started.update(kw)
    txt = panel.sim_start({"n": 3, "speed": 5})
    assert started["speed"] == 1.0
    assert "1×" in txt
    local = Panel(cfg, mode="local")
    local.broker_ok = lambda: True
    local.runner.start = lambda **kw: started.update(kw)
    local.sim_start({"n": 3, "speed": 5})
    assert started["speed"] == 5.0


def test_public_broker_tolerates_board_pauses(cfg):
    """The board on wokwi.com freezes for up to ~10 s when its browser tab is throttled (no message lost,
    its clock stopped too). On the public broker the link timeout matches the broker's own Last Will
    delay (1.5 × keepalive); on the local broker it stays short."""
    from operator_panel.server import Panel
    rate = cfg["telemetry"]["rate_hz"]
    public = Panel(cfg, mode="public").cfg["fdi"]["timeout"]["missing_msgs"] / rate
    local = Panel(cfg, mode="local").cfg["fdi"]["timeout"]["missing_msgs"] / rate
    assert public == 1.5 * cfg["mqtt"]["keepalive_s"] and public > 10.3
    assert local == cfg["fdi"]["timeout"]["missing_msgs"] / rate


def test_offline_wokwi_board_stays_listed(cfg):
    """The Wokwi board is listed even when only its retained `offline` status is known (it has sent no
    telemetry yet): at its base, as not seen. Once it has reported, it keeps its last known position.
    Python drones known only from a stale retained status are not listed."""
    from common.config import mqtt_prefix
    tp = Topics(mqtt_prefix(cfg))
    st = PanelState(cfg, tp)
    st.on_message(tp.status("W1"), b"offline")
    st.on_message(tp.status("D7"), b"offline")
    w = st.snapshot()["drones"]
    assert set(w) == {"W1"}
    assert w["W1"]["online"] is False and w["W1"]["seen"] is False
    assert w["W1"]["base"] == cfg["wokwi"]["base_xy_m"]
    st.on_message(tp.status("W1"), b"online")
    st.on_message(tp.telemetry("W1"), json.dumps({"drone_id": "W1", "t": 5.0, "seq": 1, "mode": "SEARCH",
                                                  "gps": {"x": 40.0, "y": 12.0}}).encode())
    st.on_message(tp.status("W1"), b"offline")
    w = st.snapshot()["drones"]["W1"]
    assert w["online"] is False and w["seen"] is True
    assert w["reported"] == [40.0, 12.0] and w["base"] is None


def test_sensor_history_for_board_without_truth():
    """The Wokwi board is not in the Python simulator's ground truth: its charts come from its own
    telemetry (no true altitude, no GPS error). A simulator restart does not wipe them, a board restart does."""
    from operator_panel.live import SensorHistory
    h = SensorHistory()

    def tel(did, t, alt=30.0):
        return {"drone_id": did, "t": t, "gps": {"x": 1.0, "y": 2.0, "alt_m": alt}, "baro": {"alt_m": alt - 1},
                "thermal": {"t_max": 20.0, "t_mean": 18.0}, "battery_pct": 99.0}

    h.truth({"t": 1.0, "drones": {"D1": {"x": 0, "y": 0, "z": 0, "faults": []}}})
    for t in (1.0, 1.5, 2.0):
        h.telemetry("W1", tel("W1", t))
    pts = h.get("W1")
    assert [p["t"] for p in pts] == [1.0, 1.5, 2.0]
    assert pts[0]["gps_alt"] == 30.0 and pts[0]["baro_alt"] == 29.0 and pts[0]["z"] is None and pts[0]["gps_err"] is None
    h.truth({"t": 50.0, "drones": {"D1": {"x": 0, "y": 0, "z": 0, "faults": []}}})
    h.truth({"t": 0.5, "drones": {"D1": {"x": 0, "y": 0, "z": 0, "faults": []}}})   # simulator restarted
    assert len(h.get("W1")) == 3 and len(h.get("D1")) == 1
    h.telemetry("W1", tel("W1", 0.5))                                          # board restarted
    assert [p["t"] for p in h.get("W1")] == [0.5]
    assert h.get("D1") and h.get("D1")[0]["t"] == 0.5


def test_world_without_drones_holds_operator_victims(cfg):
    """With only the Wokwi node, the simulator runs with 0 drones as the world: it keeps the scenario's
    victims, accepts the ones placed from the panel and reports them in the ground truth."""
    sim = SwarmSim(cfg, 0, SimClock(cfg["sim"]["dt_s"], fast=True))
    assert sim.drones == {}
    n0 = len(sim.truth()["victims"])
    assert n0 == cfg["scenario"]["n_victims"]
    sim.submit_victim_cmd({"cmd": "add", "x": 120.0, "y": 80.0, "temp_c": 34.0})
    sim.run(1.0)
    vs = sim.truth()["victims"]
    assert len(vs) == n0 + 1 and any(v["x"] == 120.0 and v["y"] == 80.0 for v in vs)
