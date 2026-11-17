"""Stage 4: residual generation (§5.1, §16.3)."""
from __future__ import annotations

import pytest

from dispatcher.fdi.residuals import ResidualGenerator, ThermalMap

TRUST = {"gps": True, "baro": True, "thermal": True}


def msg(drone="D1", t=1.0, x=100.0, y=100.0, gz=30.0, baro=30.0, tm=18.0, vx=0.0, vy=0.0, vz=0.0, mode="SEARCH"):
    return {"drone_id": drone, "t": t, "seq": int(t * 2),
            "gps": {"x": x, "y": y, "alt_m": gz, "hdop": 0.9, "sats": 11},
            "baro": {"pressure_hpa": 1000.0, "alt_m": baro}, "thermal": {"t_max": tm + 0.5, "t_mean": tm},
            "cmd_vel": {"vx": vx, "vy": vy, "vz": vz}, "mode": mode, "battery_pct": 90}


@pytest.fixture
def gen(cfg):
    return ResidualGenerator(cfg)


def _fly(gen, n, t0=10.0, dt=0.5, vx=4.0, x0=100.0, bias=0.0, trust=TRUST, drone="D1", **kw):
    out = []
    for k in range(n):
        t = t0 + k * dt
        out.append(gen.update(msg(drone, t, x=x0 + vx * (t - t0) + bias * (k > 0), vx=vx, **kw), trust, t))
    return out


def test_consistent_flight_gives_zero_gps_residual(gen):
    res = _fly(gen, 20)
    assert res[0]["gps_model_x"] is None                  # the first message initializes
    assert all(abs(r["gps_model_x"][0]) < 1e-9 and abs(r["gps_model_y"][0]) < 1e-9 for r in res[1:])
    assert gen.position("D1") == pytest.approx((100.0 + 4.0 * 9.5, 100.0))


def test_gps_bias_is_gated_and_persists(gen, cfg):
    """The 15 m jump is above the 3σ gate ⇒ the reference does not absorb it; continues on dead-reckoning."""
    _fly(gen, 10)
    t0 = 15.0
    res = [gen.update(msg(t=t0 + k * 0.5, x=120.0 + 4.0 * k * 0.5 + 15.0, vx=4.0), TRUST, t0 + k * 0.5)
           for k in range(0, 21)]
    assert all(r["gps_model_x"][0] == pytest.approx(15.0, abs=1e-6) for r in res)
    assert gen.position("D1")[0] == pytest.approx(120.0 + 4.0 * 10.0)


def test_untrusted_gps_switches_to_dead_reckoning(gen):
    """§16.3: with GPS in SUSPECT/FAULTY, the reference follows only the commanded velocity."""
    _fly(gen, 10)
    distrust = {**TRUST, "gps": False}
    for k in range(0, 11):
        gen.update(msg(t=15.0 + k * 0.5, x=120.0 + 2.0 * k * 0.5 + 1.0, vx=4.0), distrust, 15.0 + k * 0.5)
    assert gen.position("D1")[0] == pytest.approx(100.0 + 4.0 * (20.0 - 10.0))   # commanded velocity only


def test_reference_anchored_while_trusted(gen, cfg):
    """A small deviation (below the gate) is absorbed gradually: the reference is not open-loop dead-reckoning."""
    _fly(gen, 30)                              # warm-up is over
    for k in range(1, 200):
        t = 24.5 + k * 0.5
        gen.update(msg(t=t, x=100.0 + 4.0 * (t - 10.0) + 2.0, vx=4.0), TRUST, t)
    assert gen.position("D1")[0] == pytest.approx(100.0 + 4.0 * (t - 10.0) + 2.0, abs=0.05)


def test_boot_init_and_level_snap(gen, cfg):
    gen.update(msg(t=0.5, baro=1.0, vz=2.0, x=0, y=0), TRUST, 0.5)
    assert gen.altitude("D1") == pytest.approx(1.0)
    t = 0.5
    for _ in range(28):                         # climb at 2 m/s
        t += 0.5
        gen.update(msg(t=t, vz=2.0, x=0, y=0), TRUST, t)
    gen.update(msg(t=t + 0.5, vz=0.0, x=0, y=0), TRUST, t + 0.5)
    gen.update(msg(t=t + 1.0, vz=0.0, x=0, y=0), TRUST, t + 1.0)
    assert gen.altitude("D1") == cfg["swarm"]["cruise_alt_m"]


def test_airborne_restart_uses_gps_altitude(gen):
    gen.update(msg(t=100.0, gz=27.0), TRUST, 100.0)
    assert gen.altitude("D1") == 27.0


def _swarm_step(gen, t, baros, gz=30.0):
    out = {}
    for i, b in enumerate(baros):
        out[f"D{i + 1}"] = gen.update(msg(f"D{i + 1}", t, x=50.0 * i, baro=b, gz=gz), TRUST, t)
    return out


def test_swarm_baro_removes_common_weather_offset(gen):
    for k in range(10):                        # all +2 m (weather)
        _swarm_step(gen, 100.0 + 0.5 * k, [32.0, 32.0, 32.0, 32.0])
    for k in range(10, 20):                    # then D3 another +5 m (fault)
        out = _swarm_step(gen, 100.0 + 0.5 * k, [32.0, 32.0, 37.0, 32.0])
    assert out["D1"]["swarm_baro"][0] == pytest.approx(0.0, abs=1e-6)
    assert out["D1"]["alt_baro_gps"][0] == pytest.approx(0.0, abs=1e-6)
    assert out["D3"]["swarm_baro"][0] == pytest.approx(5.0, abs=1e-6)
    assert out["D3"]["alt_baro_gps"][0] == pytest.approx(5.0, abs=1e-6)


def test_swarm_baro_needs_min_peers(gen):
    out = _swarm_step(gen, 100.0, [30.0, 30.0])
    assert out["D1"]["swarm_baro"] is None


def test_baro_dyn_detects_step(gen):
    _fly(gen, 30, vx=0.0)
    r = gen.update(msg(t=25.0, baro=36.0), TRUST, 25.0)
    assert r["baro_dyn"][0] == pytest.approx(6.0, abs=1e-6)


def test_thermal_map_self_exclusion_and_purge():
    m = ThermalMap(cell_m=10, radius_m=20, min_samples=3, max_per_cell=50, self_exclude_s=20)
    for k in range(5):
        m.add("D1", 10.0 + k, 100.0 + k, 100.0, 18.0)
    assert m.expected("D1", 20.0, 100.0, 100.0) is None      # too recent, own samples
    assert m.expected("D2", 20.0, 100.0, 100.0) == 18.0
    assert m.expected("D1", 40.0, 100.0, 100.0) == 18.0
    assert m.expected("D2", 20.0, 200.0, 200.0) is None       # far away
    assert m.purge("D1", 12.0) == 3
    assert m.expected("D2", 20.0, 100.0, 100.0) is None


def test_thermal_swarm_fallback_when_map_empty(gen):
    for i, tm in enumerate([17.0, 18.0, 19.0, 30.0]):
        r = gen.update(msg(f"D{i + 1}", 5.0, x=100.0 * i, tm=tm), TRUST, 5.0)
    assert r["thermal_local"] is None
    assert r["thermal_swarm"][0] == pytest.approx(12.0)


def test_thermal_local_against_map(gen):
    for k in range(10):                       # D2 passes next to the point
        gen.update(msg("D2", 1.0 + k, x=95.0 + k, y=100.0, tm=18.0), TRUST, 1.0 + k)
    r = gen.update(msg("D1", 12.0, x=100.0, y=105.0, tm=23.0), TRUST, 12.0)
    assert r["thermal_local"][0] == pytest.approx(5.0)
