"""Stage 4: statistical detectors (§5.2)."""
from __future__ import annotations

import numpy as np
import pytest

from dispatcher.fdi.detectors import (Cusum, DetectorBank, Ewma, KOfN, StuckDetector, VarianceRatio,
                                      timed_out)


@pytest.fixture
def rng():
    return np.random.default_rng(123)


def test_k_of_n():
    d = KOfN(3.0, 3, 5)
    seq = [0, 4, 0, 4, 0, 4, 0, 0, 0]
    out = [d.update(z) for z in seq]
    assert out == [False, False, False, False, False, True, False, False, False]


def test_k_of_n_ignores_isolated_spike():
    d = KOfN(3.0, 3, 5)
    assert not any(d.update(z) for z in [0, 0, 10, 0, 0, 0, -10, 0])


def test_cusum_quiet_on_nominal_noise(rng):
    """The σ values in config are ~20% above the measured ones (std(z) ≈ 0.8, DECISIONS D-33):
    with k = 0.5, h = 8 no alarm appears in 20 000 samples (~3 h at 2 Hz)."""
    d = Cusum(0.5, 8.0, 16.0)
    assert sum(d.update(z) for z in rng.normal(0, 0.82, 20000)) == 0


@pytest.mark.parametrize("shift", [1.0, -1.0])
def test_cusum_detects_small_bias(rng, shift):
    d = Cusum(0.5, 8.0, 16.0)
    for k, z in enumerate(rng.normal(shift, 1, 200)):
        if d.update(z):
            break
    assert k < 40           # ~ h / (|shift| − k) = 16 steps on average


def test_cusum_cap_bounds_recovery():
    d = Cusum(0.5, 8.0, 16.0)
    for _ in range(1000):
        d.update(10.0)
    steps = 0
    while d.update(0.0):
        steps += 1
    assert steps == 15      # (cap − h) / k − 1


def test_ewma(rng):
    d = Ewma(0.1, 3.0)
    assert sum(d.update(z) for z in rng.normal(0, 1, 5000)) < 50
    d = Ewma(0.1, 3.0)
    assert any(d.update(z) for z in rng.normal(1.5, 1, 50))


def test_variance_ratio(rng):
    d = VarianceRatio(20, 4.0)
    assert not any(d.update(z) for z in rng.normal(0, 1, 2000))
    assert any(d.update(z) for z in rng.normal(0, 4, 40))


def test_variance_ignores_constant_offset():
    d = VarianceRatio(20, 4.0)
    assert not any(d.update(z) for z in [8.0] * 50)


def test_stuck(rng):
    d = StuckDetector(10, 0.4, 0.01)
    assert not any(d.update(v) for v in 30 + rng.normal(0, 0.4, 500))
    out = [d.update(31.234) for _ in range(10)]
    assert out[-1] and not out[-2]
    assert not d.update(None)          # missing data empties the window


def test_timed_out():
    assert not timed_out(None, 10.0, 2.0)
    assert not timed_out(9.0, 10.0, 2.0)
    assert timed_out(7.5, 10.0, 2.0)


def test_bank_missing_residual_raises_no_alarm(cfg):
    b = DetectorBank(cfg)
    for _ in range(5):
        flags = b.update(10.0)
    assert flags["threshold"]
    assert not any(b.update(None).values())
    assert b.update(10.0)["threshold"]          # the internal state was kept
    only = DetectorBank(cfg, ("threshold",))
    assert set(only.update(0.0)) == {"threshold"}
