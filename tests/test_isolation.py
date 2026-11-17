"""Stage 5: the signature matrix, type classification and the state machine (§5.3, §5.4)."""
from __future__ import annotations

import numpy as np
import pytest

from dispatcher.fdi.isolation import RESIDUALS, SIGNATURES, classify, isolate, residual_alarms
from dispatcher.fdi.state_machine import FAULTY, OK, RECOVERING, SUSPECT, SensorStateMachine


def act(*names):
    return {r: r in names for r in RESIDUALS}


# --- isolation ---

def test_signature_matrix_matches_spec():
    assert SIGNATURES["gps"] == {"r_gps_model": 1, "r_alt_baro_gps": 1, "r_baro_dyn": 0,
                                 "r_swarm_baro": 0, "r_thermal_local": 0}
    assert [r for r, v in SIGNATURES["baro"].items() if v] == ["r_alt_baro_gps", "r_baro_dyn", "r_swarm_baro"]
    assert [r for r, v in SIGNATURES["thermal"].items() if v] == ["r_thermal_local"]


@pytest.mark.parametrize("active,expected", [
    (act(), set()),
    (act("r_gps_model"), {"gps"}),
    (act("r_gps_model", "r_alt_baro_gps"), {"gps"}),
    (act("r_alt_baro_gps"), {"gps"}),                                   # vertical GPS, clean baro
    (act("r_alt_baro_gps", "r_baro_dyn", "r_swarm_baro"), {"baro"}),
    (act("r_swarm_baro"), {"baro"}),
    (act("r_thermal_local"), {"thermal"}),
    (act("r_gps_model", "r_baro_dyn"), {"gps", "baro"}),               # two faults on the same drone
])
def test_isolation_cases(active, expected):
    ev = isolate(active, {})
    assert {s for s, e in ev.items() if e.active} == expected


def test_confidence_reflects_signature_match():
    ev = isolate(act("r_alt_baro_gps", "r_baro_dyn", "r_swarm_baro"), {})
    assert ev["baro"].confidence == 1.0
    assert isolate(act("r_gps_model"), {})["gps"].confidence == 0.5


def test_direct_evidence():
    ev = isolate(act(), {"thermal": {"stuck"}, "baro": {"null"}})
    assert ev["thermal"].active and ev["thermal"].reasons == ("stuck",) and ev["thermal"].confidence == 1.0
    assert ev["baro"].active and not ev["gps"].active


def test_residual_alarms_groups_streams():
    a = residual_alarms({"gps_model_y": {"cusum": True}, "thermal_swarm": {"threshold": True}})
    assert a["r_gps_model"] and a["r_thermal_local"] and not a["r_baro_dyn"]


# --- classification ---

def _hist(r, t0=0.0, dt=0.5, sigma=1.0, vals=None):
    return [(t0 + k * dt, float(v), float(v) / sigma, None if vals is None else float(vals[k]))
            for k, v in enumerate(r)]


@pytest.fixture
def rng():
    return np.random.default_rng(5)


def test_classify_direct(cfg):
    assert classify("baro", {"stuck"}, [], 0.0, cfg) == "stuck"
    assert classify("thermal", {"null"}, [], 0.0, cfg) == "dropout"


def test_classify_step_is_bias(cfg, rng):
    r = np.r_[rng.normal(0, 0.4, 60), 5 + rng.normal(0, 0.4, 60)]
    assert classify("baro", (), _hist(r, sigma=0.5), 30.0, cfg) == "bias"


def test_classify_gps_jump(cfg, rng):
    r = np.r_[rng.normal(0, 2, 60), 50 + rng.normal(0, 2, 20)]
    assert classify("gps", (), _hist(r, sigma=2.5), 30.0, cfg) == "jump"


def test_classify_ramp_is_drift(cfg, rng):
    t = np.arange(120) * 0.5
    r = np.where(t < 30, 0.0, 0.1 * (t - 30)) + rng.normal(0, 0.4, 120)
    assert classify("baro", (), _hist(r, sigma=0.5), 30.0, cfg) == "drift"


def test_classify_noise_and_spike(cfg, rng):
    noise = np.r_[rng.normal(0, 0.4, 60), rng.normal(0, 4.0, 40)]
    assert classify("baro", (), _hist(noise, sigma=0.5), 30.0, cfg) == "noise"
    spikes = np.r_[rng.normal(0, 0.4, 60), rng.normal(0, 0.4, 40)]
    spikes[[62, 70, 81, 93]] += [10, -10, 10, -10]
    assert classify("baro", (), _hist(spikes, sigma=0.5), 30.0, cfg) == "spike"


def test_classify_scale_when_value_varies(cfg, rng):
    """Scale is distinguishable from drift only when the value varies non-monotonically (climbs/descents)."""
    t = np.arange(80) * 0.5
    vals = 25 + 15 * np.sin(t / 3)
    r = np.r_[np.zeros(40), 0.2 * vals[40:]] + rng.normal(0, 0.1, 80)
    assert classify("baro", (), _hist(r, sigma=0.5, vals=vals), 20.0, cfg) == "scale"
    flat = np.r_[np.zeros(40), 0.2 * 30 + rng.normal(0, 0.1, 40)]
    assert classify("baro", (), _hist(flat, sigma=0.5, vals=np.full(80, 30.0)), 20.0, cfg) == "bias"


# --- state machine ---

def run(sm, evidence, **kw):
    states = []
    for k, e in enumerate(evidence):
        sm.update(e, float(k), **kw)
        states.append(sm.state)
    return states


def test_transient_alarm_returns_to_ok():
    sm = SensorStateMachine(persistence=5, hysteresis=3)
    assert run(sm, [1, 1, 0, 0]) == [SUSPECT, SUSPECT, OK, OK]
    assert sm.t_detect is None


def test_persistence_then_hysteresis():
    sm = SensorStateMachine(persistence=3, hysteresis=3)
    states = run(sm, [1, 1, 1, 1, 0, 0, 0, 0])
    assert states == [SUSPECT, SUSPECT, FAULTY, FAULTY, RECOVERING, RECOVERING, OK, OK]
    assert sm.history[1] == (2.0, FAULTY)


def test_intermittent_fault_stays_faulty():
    """§11.10: a fault that appears/disappears → hysteresis prevents OK/FAULTY oscillation."""
    sm = SensorStateMachine(persistence=3, hysteresis=4)
    states = run(sm, [1, 1, 1] + [0, 0, 1] * 5)
    assert OK not in states[2:]
    t_detect = sm.t_detect
    assert t_detect == 2.0


def test_immediate_and_blocked_confirmation():
    sm = SensorStateMachine(persistence=2, hysteresis=2)
    sm.update(True, 0.0, immediate=True)
    assert sm.state == FAULTY and sm.t_detect == 0.0
    sm2 = SensorStateMachine(persistence=2, hysteresis=2)
    assert run(sm2, [1] * 6, can_confirm=False) == [SUSPECT] * 6


def test_force_link_fault():
    sm = SensorStateMachine(persistence=5, hysteresis=2)
    assert sm.force(FAULTY, 10.0) and sm.t_detect == 10.0 and sm.t_onset == 10.0
    assert not sm.force(FAULTY, 11.0)
