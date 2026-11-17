"""Stage 2: the fault injector (§4.4)."""
from __future__ import annotations

import numpy as np
import pytest

from drone_sim.faults import Fault, FaultInjector

SIGMAS = {"gps": {"x": 2.0, "y": 2.0, "alt_m": 3.0}, "baro": {"alt_m": 0.4},
          "thermal": {"t_max": 0.4, "t_mean": 0.4}}
GPS = {"x": 10.0, "y": 20.0, "alt_m": 30.0}


@pytest.fixture
def inj(cfg):
    return FaultInjector(cfg, np.random.default_rng(0), SIGMAS)


def F(sensor, type, t_start=0.0, duration=None, **params):
    return Fault("D1", sensor, type, t_start, duration, params)


@pytest.mark.parametrize("sensor,type", [("gps", "scale"), ("baro", "jump"), ("thermal", "jump"),
                                         ("all", "bias"), ("lidar", "bias")])
def test_invalid_combinations_rejected(sensor, type):
    with pytest.raises(ValueError):
        F(sensor, type)


def test_unknown_type_rejected():
    with pytest.raises(ValueError):
        F("gps", "melt")


def test_time_window():
    f = F("gps", "bias", t_start=10.0, duration=5.0)
    assert not f.active(9.99) and f.active(10.0) and f.active(14.99) and not f.active(15.0)
    assert F("gps", "bias", t_start=10.0).active(1e9)          # permanent


def test_from_dict_spec_example(cfg, inj):
    f = Fault.from_dict({"drone_id": "D2", "sensor": "baro", "type": "drift", "t_start": 60,
                         "duration": 120, "params": {"rate_m_per_s": 0.05}})
    inj.add(f)
    assert inj.apply("baro", {"alt_m": 30.0}, 160.0)["alt_m"] == pytest.approx(35.0)
    assert inj.apply("baro", {"alt_m": 30.0}, 59.0)["alt_m"] == 30.0
    assert inj.apply("baro", {"alt_m": 30.0}, 180.0)["alt_m"] == 30.0


def test_bias_default_channel_and_value(cfg, inj):
    inj.add(F("gps", "bias"))
    out = inj.apply("gps", GPS, 1.0)
    assert out["x"] == GPS["x"] + cfg["faults"]["bias_default"]["gps"]
    assert out["y"] == GPS["y"] and out["alt_m"] == GPS["alt_m"]


def test_bias_per_channel_dict(inj):
    inj.add(F("gps", "bias", offset={"x": 10.0, "y": -5.0}))
    out = inj.apply("gps", GPS, 0.0)
    assert (out["x"], out["y"], out["alt_m"]) == (20.0, 15.0, 30.0)


def test_jump_default(cfg, inj):
    inj.add(F("gps", "jump", t_start=5.0, duration=10.0))
    assert inj.apply("gps", GPS, 6.0)["x"] == GPS["x"] + cfg["faults"]["jump_default_m"]
    assert inj.apply("gps", GPS, 16.0)["x"] == GPS["x"]


def test_scale_thermal(inj):
    inj.add(F("thermal", "scale", factor=1.5))
    out = inj.apply("thermal", {"t_max": 20.0, "t_mean": 10.0}, 0.0)
    assert out == {"t_max": 30.0, "t_mean": 15.0}


def test_stuck_freezes_last_reading_then_releases(inj):
    inj.add(F("baro", "stuck", t_start=2.0, duration=3.0))
    assert inj.apply("baro", {"alt_m": 30.0}, 1.0)["alt_m"] == 30.0
    assert inj.apply("baro", {"alt_m": 31.0}, 1.5)["alt_m"] == 31.0      # last reading
    for t, live in ((2.0, 35.0), (3.0, 40.0), (4.9, 50.0)):
        assert inj.apply("baro", {"alt_m": live}, t)["alt_m"] == 31.0
    assert inj.apply("baro", {"alt_m": 60.0}, 5.0)["alt_m"] == 60.0


def test_noise_increases_variance(cfg, inj):
    inj.add(F("thermal", "noise"))
    vals = np.array([inj.apply("thermal", {"t_max": 20.0, "t_mean": 18.0}, 0.0)["t_max"] for _ in range(4000)])
    expected = cfg["faults"]["noise_factor"] * SIGMAS["thermal"]["t_max"]
    assert vals.std() == pytest.approx(expected, rel=0.08)


def test_spike_rate_and_magnitude(cfg, inj):
    inj.add(F("baro", "spike", prob=0.2, magnitude=10.0))
    vals = np.array([inj.apply("baro", {"alt_m": 30.0}, 0.0)["alt_m"] for _ in range(5000)])
    spikes = vals != 30.0
    assert spikes.mean() == pytest.approx(0.2, abs=0.02)
    assert set(np.abs(vals[spikes] - 30.0).round(6)) == {10.0}


def test_sensor_dropout_returns_none(inj):
    inj.add(F("thermal", "dropout", t_start=1.0, duration=1.0))
    assert inj.apply("thermal", {"t_max": 20.0, "t_mean": 18.0}, 1.5) is None
    assert inj.apply("thermal", {"t_max": 20.0, "t_mean": 18.0}, 2.5) is not None


def test_total_dropout_flag(inj):
    inj.add(F("all", "dropout", t_start=1.0, duration=1.0))
    assert not inj.message_dropped(0.5) and inj.message_dropped(1.0) and not inj.message_dropped(2.0)


def test_faults_compose_in_order(inj):
    inj.add(F("baro", "scale", factor=2.0))
    inj.add(F("baro", "bias", offset=1.0))
    assert inj.apply("baro", {"alt_m": 10.0}, 0.0)["alt_m"] == 21.0


def test_clear(inj):
    inj.add(F("gps", "bias"))
    inj.add(F("baro", "bias"))
    inj.clear("gps")
    assert [f.sensor for f in inj.faults] == ["baro"]
    inj.clear()
    assert inj.faults == []


def test_fault_does_not_change_noise_stream(make_drone):
    """Sensor noise is identical with/without a fault; only the affected channels differ, within the window."""
    a, b = make_drone(seed=3), make_drone(seed=3)
    b.faults.add(Fault("D1", "gps", "noise", 1.0, 2.0, {}))
    for k in range(1, 41):
        t = k * 0.1
        ma, mb = a.telemetry(t), b.telemetry(t)
        assert ma["baro"] == mb["baro"] and ma["thermal"] == mb["thermal"]
        if 1.0 <= t < 3.0:
            assert ma["gps"]["x"] != mb["gps"]["x"]
        else:
            assert ma["gps"] == mb["gps"]
