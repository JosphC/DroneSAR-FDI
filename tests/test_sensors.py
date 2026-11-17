"""Stage 2: scenario and sensor models (§4)."""
from __future__ import annotations

import numpy as np
import pytest

from common.physics import alt_from_pressure, pressure_from_alt
from drone_sim.sensors import BaroSensor, GpsSensor, ThermalSensor, Truth

N = 4000


def _samples(sensor, truth, t=0.0, n=N):
    reads = [sensor.read(truth, t) for _ in range(n)]
    return {k: np.array([r[k] for r in reads]) for k in reads[0]}


def test_barometric_formula_roundtrip():
    for h in (0.0, 30.0, 120.0, 1000.0):
        assert alt_from_pressure(pressure_from_alt(h, 1013.25), 1013.25) == pytest.approx(h, abs=1e-6)
    assert alt_from_pressure(1013.25, 1013.25) == 0.0


def test_gps_noise_matches_config(cfg):
    s = GpsSensor(cfg, np.random.default_rng(1))
    smp = _samples(s, Truth(100.0, 200.0, 30.0))
    sigma = cfg["sensors"]["gps"]["sigma_m"]
    for k, true in (("x", 100.0), ("y", 200.0)):
        assert smp[k].mean() == pytest.approx(true, abs=0.15)
        assert smp[k].std() == pytest.approx(sigma, rel=0.08)
    assert smp["alt_m"].std() == pytest.approx(cfg["sensors"]["gps"]["sigma_alt_m"], rel=0.08)


def test_baro_noise_and_weather_drift(cfg, scenario):
    s = BaroSensor(cfg, np.random.default_rng(2), scenario)
    t = 100.0
    smp = _samples(s, Truth(0.0, 0.0, 30.0), t)
    expected = alt_from_pressure(pressure_from_alt(30.0, scenario.base_pressure_hpa(t)), cfg["scenario"]["p0_hpa"])
    assert smp["alt_m"].mean() == pytest.approx(expected, abs=0.05)
    assert smp["alt_m"].std() == pytest.approx(cfg["sensors"]["baro"]["sigma_alt_m"], rel=0.08)


def test_baro_message_pressure_consistent_with_alt(cfg, scenario):
    s = BaroSensor(cfg, np.random.default_rng(3), scenario)
    msg = s.to_msg({"alt_m": 42.0})
    assert alt_from_pressure(msg["pressure_hpa"], cfg["scenario"]["p0_hpa"]) == pytest.approx(42.0, abs=0.05)


def test_pressure_drift_is_slow_and_bounded(cfg, scenario):
    ts = np.arange(0.0, 7200.0, 1.0)
    p = np.array([scenario.base_pressure_hpa(t) for t in ts])
    slope = np.abs(np.diff(p)).max()
    assert slope <= cfg["scenario"]["pressure_drift_hpa_per_s"] * 1.001
    assert p.max() > p.min()


def test_thermal_background_in_range(cfg, scenario):
    rng = np.random.default_rng(4)
    xs, ys = rng.uniform(0, 500, 2000), rng.uniform(0, 500, 2000)
    bg = scenario.background_temp(xs, ys)
    lo, hi = cfg["scenario"]["thermal_background_c"]
    assert bg.min() >= lo - 1e-9 and bg.max() <= hi + 1e-9


def test_thermal_sees_victim_only_nearby(cfg, scenario):
    v = scenario.victims[0]
    t_max, t_mean = scenario.thermal_view(v.x, v.y)
    assert t_max == pytest.approx(v.temp_c, abs=0.5)
    assert t_mean < t_max
    far_x = v.x + 3 * cfg["scenario"]["thermal_fov_radius_m"]
    far_max, _ = scenario.thermal_view(far_x, v.y)
    assert far_max <= cfg["scenario"]["thermal_background_c"][1] + 0.5


def test_thermal_noise(cfg, scenario):
    s = ThermalSensor(cfg, np.random.default_rng(5), scenario)
    smp = _samples(s, Truth(250.0, 250.0, 30.0))
    assert smp["t_max"].std() == pytest.approx(cfg["sensors"]["thermal"]["sigma_c"], rel=0.08)


def test_dropout_channels_become_null(cfg, scenario):
    assert GpsSensor(cfg, np.random.default_rng(0)).to_msg(None)["x"] is None
    assert BaroSensor(cfg, np.random.default_rng(0), scenario).to_msg(None) == {"pressure_hpa": None, "alt_m": None}


def test_victims_inside_area_with_margin(cfg, scenario):
    m = cfg["scenario"]["victim_margin_m"]
    assert len(scenario.victims) == cfg["scenario"]["n_victims"]
    for v in scenario.victims:
        assert m <= v.x <= scenario.width - m and m <= v.y <= scenario.height - m


def test_cell_of_clips_to_grid(scenario):
    assert scenario.cell_of(0.0, 0.0) == (0, 0)
    assert scenario.cell_of(499.9, 499.9) == (9, 9)
    assert scenario.cell_of(500.0, -3.0) == (9, 0)
    assert scenario.cell_center(0, 0) == (25.0, 25.0)


def test_scenario_reproducible(cfg):
    from drone_sim.scenario import Scenario
    a = Scenario(cfg, np.random.default_rng(7))
    b = Scenario(cfg, np.random.default_rng(7))
    assert a.victims == b.victims
    assert a.thermal_view(123.0, 321.0) == b.thermal_view(123.0, 321.0)
