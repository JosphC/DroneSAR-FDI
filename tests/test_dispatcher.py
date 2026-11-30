"""Stage 3: reception, storage and logging in the dispatcher (in-process and over MQTT)."""
from __future__ import annotations

import ast
import csv
import json
import threading
import time
from pathlib import Path

import paho.mqtt.client as mqtt

from common import messages
from common.clock import SimClock
from dispatcher.logger import TELEMETRY_CSV_COLUMNS, RunLogger, flatten
from dispatcher.main import Dispatcher
from dispatcher.mqtt_client import DispatcherMqttClient
from drone_sim.swarm_sim import SwarmSim

ROOT = Path(__file__).resolve().parent.parent


def _read_jsonl(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]


def test_flatten():
    assert flatten({"a": 1, "b": {"c": 2, "d": {"e": None}}}) == {"a": 1, "b.c": 2, "b.d.e": None}


def test_logger_writes_jsonl_and_csv(cfg, tmp_path):
    with RunLogger(cfg, run_id="r1", base_dir=tmp_path) as lg:
        sim = SwarmSim(cfg, 1, SimClock(0.1, fast=True))
        while sim.clock.t < 1.0:
            for m in sim.step():
                lg.log_telemetry(m, rx_wall=123.0)
        lg.log_event("status", 1.0, drone_id="D1", status="online")
    d = tmp_path / "r1"
    tele = _read_jsonl(d / "telemetry.jsonl")
    assert [m["seq"] for m in tele] == [1, 2] and tele[0]["rx_wall"] == 123.0
    assert _read_jsonl(d / "events.jsonl")[0]["kind"] == "status"
    with open(d / "telemetry.csv", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    assert tuple(rows[0]) == TELEMETRY_CSV_COLUMNS
    assert float(rows[1]["gps.x"]) == tele[1]["gps"]["x"]


def test_dispatcher_in_process_logs_gaps(cfg, tmp_path):
    """SwarmSim → Dispatcher directly (no MQTT), with a 2 s total dropout on D2."""
    sim = SwarmSim(cfg, 3, SimClock(cfg["sim"]["dt_s"], fast=True))
    sim.schedule_faults([{"drone_id": "D2", "sensor": "all", "type": "dropout", "t_start": 5.0, "duration": 2.0}])
    with RunLogger(cfg, run_id="r2", base_dir=tmp_path) as lg:
        disp = Dispatcher(cfg, lg)
        sim.sinks.append(disp.handle_telemetry)
        sim.run(20.0)
    s = disp.store.summary()
    rate = cfg["telemetry"]["rate_hz"]
    assert s["D1"]["rx"] == 20 * rate and s["D1"]["lost"] == 0
    assert s["D2"]["lost"] == 2 * rate and s["D2"]["rx"] == 18 * rate
    events = _read_jsonl(tmp_path / "r2" / "events.jsonl")
    gaps = [e for e in events if e["kind"] == "seq_gap"]
    assert len(gaps) == 1 and gaps[0]["drone_id"] == "D2" and gaps[0]["lost"] == 2 * rate
    assert gaps[0]["t"] == 7.0
    assert {e["drone_id"] for e in events if e["kind"] == "drone_seen"} == {"D1", "D2", "D3"}
    assert len(_read_jsonl(tmp_path / "r2" / "telemetry.jsonl")) == 58 * rate


def test_fdi_side_never_imports_simulation():
    """§15: the dispatcher (including FDI) must not see the simulated ground truth."""
    offenders = []
    for py in (ROOT / "dispatcher").rglob("*.py"):
        tree = ast.parse(py.read_text(encoding="utf-8"))
        for node in ast.walk(tree):
            names = []
            if isinstance(node, ast.Import):
                names = [a.name for a in node.names]
            elif isinstance(node, ast.ImportFrom) and node.module:
                names = [node.module]
            offenders += [f"{py.name}: {n}" for n in names if n.split(".")[0] in ("drone_sim", "experiments")]
    assert offenders == []


def test_end_to_end_over_mqtt(mqtt_cfg, tmp_path):
    """3 drones over MQTT at time_scale 20 → dispatcher; a dropout injected live via <prefix>/sim/fault."""
    cfg = mqtt_cfg
    sim = SwarmSim(cfg, 3, SimClock(cfg["sim"]["dt_s"], fast=False, time_scale=20.0))
    with RunLogger(cfg, run_id="r3", base_dir=tmp_path) as lg:
        disp = Dispatcher(cfg, lg)
        client = DispatcherMqttClient(cfg, on_telemetry=disp.handle_telemetry,
                                      on_status=disp.handle_status, client_id="disp-e2e")
        client.start()
        sim.connect_mqtt()
        sim.demo_targets()

        op = mqtt.Client(mqtt.CallbackAPIVersion.VERSION2, client_id="operator-e2e")
        op.connect(cfg["mqtt"]["host"], cfg["mqtt"]["port"])
        op.loop_start()
        th = threading.Thread(target=sim.run, args=(40.0,), daemon=True)
        th.start()
        time.sleep(0.5)  # ~10 simulated s
        fault = {"drone_id": "D3", "sensor": "all", "type": "dropout", "duration": 5.0}
        op.publish(client.topics.sim_fault(), messages.encode(fault), qos=1).wait_for_publish(2.0)
        th.join(timeout=10.0)
        time.sleep(0.3)
        sim.close()
        time.sleep(0.3)
        op.loop_stop()
        op.disconnect()
        client.stop()

    s = disp.store.summary()
    rate = cfg["telemetry"]["rate_hz"]
    assert set(s) == {"D1", "D2", "D3"}
    assert all(v["status"] == "offline" for v in s.values())
    for d in ("D1", "D2"):
        assert s[d]["rx"] >= 40 * rate - 2 and s[d]["lost"] <= 2
        assert s[d]["mode"] == "SEARCH"
    assert s["D3"]["lost"] >= 5 * rate - 1          # the gap caused by the dropout
    events = _read_jsonl(tmp_path / "r3" / "events.jsonl")
    assert any(e["kind"] == "seq_gap" and e["drone_id"] == "D3" for e in events)
    assert sum(e["kind"] == "status" and e["status"] == "online" for e in events) == 3


def test_fresh_fdi_state_published_for_each_drone(cfg):
    """The FDI state is retained: on each drone's first telemetry, the dispatcher publishes a fresh
    state, so subscribers aren't left with the state from the previous run (D-78)."""
    published: list[tuple[str, dict]] = []

    class Rec:
        def send_cmd(self, drone_id, cmd): pass
        def publish_fdi(self, drone_id, state): published.append((drone_id, state))
        def publish_plan(self, plan): pass

    disp = Dispatcher(cfg, outbox=Rec())
    disp.handle_status("D1", "offline")            # the retained status arrives before telemetry
    sim = SwarmSim(cfg, 2, SimClock(cfg["sim"]["dt_s"], fast=True))
    sim.sinks.append(disp.handle_telemetry)
    while sim.clock.t < 2.0:
        sim.step()
    assert sorted(d for d, _ in published) == ["D1", "D2"]
    assert all(st[s]["status"] == "OK" for _, st in published for s in ("gps", "baro", "thermal", "link"))


def test_lagging_drone_clock_gets_sync_time(cfg):
    """Live, a Wokwi node restarted at t = 0 next to a swarm that had reached t = 900 lived in different "weather"
    (the base pressure depends on t): ~2.5 m of barometric altitude that FDI saw
    as a barometer bias. The dispatcher sends it `sync_time` with the swarm clock (D-85)."""
    sent: list[tuple[str, dict]] = []

    class Rec:
        def send_cmd(self, drone_id, cmd): sent.append((drone_id, cmd))
        def publish_fdi(self, drone_id, state): pass
        def publish_plan(self, plan): pass

    cfg["swarm"]["coordinate"] = False
    sim = SwarmSim(cfg, 3, SimClock(cfg["sim"]["dt_s"], fast=True))
    msgs = []
    sim.sinks.append(msgs.append)
    while sim.clock.t < 1.0:
        sim.step()
    first, last = msgs[0], msgs[-1]

    def at(m, did, t, seq):
        return {**m, "drone_id": did, "t": t, "seq": seq}

    live = Dispatcher(cfg, outbox=Rec(), wall_clock=True)
    live._wall0 = time.monotonic() - 900.0                      # the dispatcher has been running for 900 s
    live.handle_telemetry(at(first, "W1", 15.0, 1))            # alone: nobody to sync with
    for i, did in enumerate(("D1", "D2")):
        live.handle_telemetry(at(last, did, 900.0, 10 + i))
    live.handle_telemetry(at(first, "W1", 15.5, 2))
    live.handle_telemetry(at(first, "W1", 16.0, 3))            # cooldown: not resent immediately
    live.handle_telemetry(at(last, "D1", 900.5, 20))            # D1 is in step with the swarm
    syncs = [(d, c) for d, c in sent if c["cmd"] == "sync_time"]
    assert syncs == [("W1", {"cmd": "sync_time", "t": 900.0})]

    sent.clear()
    ff = Dispatcher(cfg, outbox=Rec())                         # fast-forward: a single clock, no sync
    for i, did in enumerate(("D1", "D2")):
        ff.handle_telemetry(at(last, did, 900.0, 10 + i))
    ff.handle_telemetry(at(first, "W1", 15.0, 1))
    assert not [c for _, c in sent if c["cmd"] == "sync_time"]


def test_clock_sync_with_single_python_drone_moves_the_board(cfg):
    """Only W1 and D1: the clock that gets moved is the one farthest from the dispatcher's clock (W1), not D1."""
    sent: list[tuple[str, dict]] = []

    class Rec:
        def send_cmd(self, drone_id, cmd): sent.append((drone_id, cmd))
        def publish_fdi(self, drone_id, state): pass
        def publish_plan(self, plan): pass

    cfg["swarm"]["coordinate"] = False
    sim = SwarmSim(cfg, 1, SimClock(cfg["sim"]["dt_s"], fast=True))
    msgs = []
    sim.sinks.append(msgs.append)
    while sim.clock.t < 1.0:
        sim.step()
    m = msgs[-1]
    live = Dispatcher(cfg, outbox=Rec(), wall_clock=True)
    live._wall0 = time.monotonic() - 900.0
    live.handle_telemetry({**m, "drone_id": "W1", "t": 15.0, "seq": 1})
    live.handle_telemetry({**m, "drone_id": "D1", "t": 899.0, "seq": 1})
    live.handle_telemetry({**m, "drone_id": "W1", "t": 15.5, "seq": 2})
    assert [(d, c["t"]) for d, c in sent if c["cmd"] == "sync_time"] == [("W1", 899.0)]


def test_offline_status_marks_link_lost_immediately(cfg):
    """An explicit `offline` (Last Will or clean stop) is certain: the link is lost at once, without
    waiting for the telemetry timeout. When telemetry resumes, the link recovers as after a timeout."""
    from drone_sim.swarm_sim import SimOutbox
    sim = SwarmSim(cfg, 2, SimClock(cfg["sim"]["dt_s"], fast=True))
    disp = Dispatcher(cfg, outbox=SimOutbox(sim))
    sim.sinks.append(disp.handle_telemetry)
    sim.run(20.0)
    assert disp.fdi.status("D1", "link") == "OK"
    disp.handle_status("D1", "online")
    disp.handle_status("D1", "offline")
    assert disp.fdi.status("D1", "link") == "FAULTY"
    assert disp.fdi.status("D2", "link") == "OK"
    assert disp.coordinator.agents["D1"].retired == "link"
    disp.handle_status("D1", "offline")                   # repeated: no new FDI change
    assert sum(1 for _, s in disp.fdi.drones["D1"].sm["link"].history if s == "FAULTY") == 1
    disp.handle_status("D1", "online")
    sim.run(40.0)                                         # telemetry resumes → hysteresis → OK
    assert disp.fdi.status("D1", "link") == "OK"
    assert disp.coordinator.agents["D1"].retired is None
