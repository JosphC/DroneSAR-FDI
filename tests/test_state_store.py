"""Stage 3: state storage in the dispatcher."""
from __future__ import annotations

import pytest

from dispatcher.state_store import StateStore


def msg(seq, t=None, drone="D1", x=1.0):
    return {"drone_id": drone, "t": seq * 0.5 if t is None else t, "seq": seq,
            "gps": {"x": x, "y": 2.0, "alt_m": 30.0, "hdop": 0.9, "sats": 11},
            "baro": {"pressure_hpa": 1010.0, "alt_m": 30.0}, "thermal": {"t_max": None, "t_mean": None},
            "cmd_vel": {"vx": 0, "vy": 0, "vz": 0}, "mode": "IDLE", "battery_pct": 100}


@pytest.fixture
def store(cfg):
    return StateStore(cfg)


def test_first_message_registers_drone(store):
    r = store.update_telemetry(msg(1))
    assert r.accepted and r.new_drone and r.lost == 0
    assert store.drone_ids() == ["D1"]
    assert store.get("D1").last["seq"] == 1


def test_seq_gap_counts_lost(store):
    store.update_telemetry(msg(1))
    r = store.update_telemetry(msg(5))
    assert r.accepted and r.lost == 3
    assert store.get("D1").n_lost == 3 and store.get("D1").n_rx == 2


def test_duplicate_and_out_of_order_rejected(store):
    store.update_telemetry(msg(3))
    assert not store.update_telemetry(msg(3)).accepted
    assert not store.update_telemetry(msg(2)).accepted
    rec = store.get("D1")
    assert rec.n_stale == 2 and rec.last["seq"] == 3 and len(rec.history) == 1


def test_history_is_bounded(cfg, store):
    n = cfg["dispatcher"]["history_len"]
    for s in range(1, n + 51):
        store.update_telemetry(msg(s))
    hist = store.get("D1").history
    assert len(hist) == n and hist[0]["seq"] == 51


def test_series_extracts_dotted_path_and_nulls(store):
    for s in range(1, 4):
        store.update_telemetry(msg(s, x=float(s)))
    assert store.series("D1", "gps.x") == [(0.5, 1.0), (1.0, 2.0), (1.5, 3.0)]
    assert store.series("D1", "gps.x", n=1) == [(1.5, 3.0)]
    assert store.series("D1", "thermal.t_max")[0] == (0.5, None)
    assert store.series("D9", "gps.x") == []


def test_restart_after_offline_resets_seq(store):
    store.update_telemetry(msg(100))
    assert store.set_status("D1", "online")
    assert not store.set_status("D1", "online")       # no change
    store.set_status("D1", "offline")
    store.set_status("D1", "online")
    r = store.update_telemetry(msg(1))
    assert r.accepted and r.lost == 0


def test_sim_time_and_summary(store):
    store.update_telemetry(msg(4, drone="D1"))
    store.update_telemetry(msg(7, drone="D2"))
    assert store.sim_time() == 3.5
    s = store.summary()
    assert s["D2"]["rx"] == 1 and s["D1"]["sensors"] == {"gps": "OK", "baro": "OK", "thermal": "OK"}


def test_sensor_state_validation(store):
    store.set_sensor_state("D1", "gps", "SUSPECT")
    assert store.get("D1").sensor_state["gps"] == "SUSPECT"
    with pytest.raises(ValueError):
        store.set_sensor_state("D1", "gps", "BROKEN")
