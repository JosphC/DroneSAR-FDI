from __future__ import annotations

import copy
import socket
import uuid

import numpy as np
import pytest

from common.config import load_config
from drone_sim.drone import VirtualDrone
from drone_sim.scenario import Scenario


def broker_up(host: str, port: int) -> bool:
    try:
        with socket.create_connection((host, port), timeout=1.0):
            return True
    except OSError:
        return False


@pytest.fixture
def cfg():
    return copy.deepcopy(load_config())


@pytest.fixture
def mqtt_cfg():
    cfg = copy.deepcopy(load_config())
    if not broker_up(cfg["mqtt"]["host"], cfg["mqtt"]["port"]):
        pytest.skip("the local MQTT broker is not running (docker compose up -d)")
    # Unique prefix per test, so retained messages don't mix between runs.
    cfg["mqtt"]["team"] = f"test-{uuid.uuid4().hex[:8]}"
    return cfg


@pytest.fixture
def scenario(cfg):
    return Scenario(cfg, np.random.default_rng(0))


@pytest.fixture
def make_drone(cfg, scenario):
    def _make(seed: int = 1, start=(100.0, 100.0), drone_id: str = "D1") -> VirtualDrone:
        return VirtualDrone(cfg, drone_id, scenario, start, seed)
    return _make
