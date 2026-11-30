"""Stage 7: the Wokwi firmware (wokwi/sketch.ino) compiled natively and compared with the Python model.

The Wokwi simulator does not run locally (wokwi-cli needs a token), so the firmware logic
(kinematics, thermal field, barometer, faults, MQTT schema) is compiled with g++ and Arduino
stubs (tests/host/) and checked against drone_sim/ and the FDI engine (§15).
The sensor chips (wokwi/chips/*.chip.c) are compiled with gcc and run via
tests/host/wokwi_host.cpp, wired to the GPIOs from diagram.json: telemetry goes through
UART, I2C and SPI as in Wokwi (D-71).

Requires gcc/g++ and ArduinoJson (Library Manager or $ARDUINOJSON_INCLUDE = .../ArduinoJson/src);
otherwise the tests are skipped.
"""
from __future__ import annotations

import json
import os
import shutil
import subprocess
from pathlib import Path

import numpy as np
import pytest

from common.clock import SimClock
from common.config import load_config, mqtt_prefix
from dispatcher.fdi.engine import FdiEngine
from dispatcher.swarm.planner import Grid, cell_path
from drone_sim.drone import VirtualDrone
from drone_sim.swarm_sim import SwarmSim
from wokwi.gen_params import OUT as PARAMS_H, render

ROOT = Path(__file__).resolve().parent.parent
PREFIX = mqtt_prefix(load_config())        # the same prefix as in params.h (generated from config)
CHIPS = ("gps", "baro", "thermal")


def diagram_nets() -> tuple[dict, dict[str, str]]:
    """diagram.json → (the diagram, "part:pin" node → representative of the electrical net)."""
    diagram = json.loads((ROOT / "wokwi/diagram.json").read_text(encoding="utf-8"))
    parent: dict[str, str] = {}

    def find(a: str) -> str:
        parent.setdefault(a, a)
        while parent[a] != a:
            a = parent[a]
        return a
    for a, b, *_ in diagram["connections"]:
        parent[find(a)] = find(b)
    return diagram, {n: find(n) for n in parent}


def esp_gpio(nets: dict[str, str], node: str) -> int | None:
    net = nets.get(node)
    gpios = [int(n[4:]) for n, r in nets.items() if r == net and n.startswith("esp:") and n[4:].isdigit()]
    return gpios[0] if net and gpios else None


def chip_pins() -> dict[str, dict[str, int]]:
    """For each chip: signal pin → the ESP32 GPIO it is wired to in diagram.json."""
    diagram, nets = diagram_nets()
    out = {}
    for part in diagram["parts"]:
        if part["type"].startswith("chip-sar-"):
            pins = json.loads((ROOT / f"wokwi/chips/{part['type'][5:]}.chip.json").read_text())["pins"]
            gp = {pin: esp_gpio(nets, f"{part['id']}:{pin}") for pin in pins if pin not in ("VCC", "GND")}
            out[part["type"][len("chip-sar-"):]] = gp
    return out


def _arduinojson() -> Path | None:
    cands = [os.environ.get("ARDUINOJSON_INCLUDE", ""),
             Path.home() / "Documents/Arduino/libraries/ArduinoJson/src",
             Path.home() / "Arduino/libraries/ArduinoJson/src"]
    return next((Path(c) for c in cands if c and (Path(c) / "ArduinoJson.h").exists()), None)


@pytest.fixture(scope="module")
def harness(tmp_path_factory):
    gcc, gxx, aj = shutil.which("gcc"), shutil.which("g++"), _arduinojson()
    if not gcc or not gxx or not aj:
        pytest.skip("gcc/g++ or ArduinoJson unavailable")
    out = tmp_path_factory.mktemp("fw")
    objs = []
    for name in CHIPS:                          # each chip has its own chip_init() → renamed
        obj = out / f"{name}.o"
        cmd = [gcc, "-c", "-std=gnu99", "-O1", "-w", f"-I{ROOT / 'wokwi/chips'}", f"-Dchip_init={name}_chip_init",
               f"-D__wokwi_api_version_1={name}_wokwi_api_version", str(ROOT / f"wokwi/chips/sar-{name}.chip.c"),
               "-o", str(obj)]
        res = subprocess.run(cmd, capture_output=True, text=True)
        assert res.returncode == 0, res.stderr[-3000:]
        objs.append(str(obj))
    exe = out / "harness.exe"
    cmd = [gxx, "-std=gnu++14", "-O1", "-w", f"-I{ROOT / 'tests/host'}", f"-I{ROOT / 'wokwi'}",
           f"-I{ROOT / 'wokwi/chips'}", f"-I{aj}", str(ROOT / "tests/host/harness.cpp"),
           str(ROOT / "tests/host/wokwi_host.cpp"), *objs, "-o", str(exe)]
    res = subprocess.run(cmd, capture_output=True, text=True)
    assert res.returncode == 0, res.stderr[-3000:]
    return exe


def run_fw_full(exe: Path, script: list[str]) -> tuple[list[str], list[str]]:
    """(stdout, stderr = the firmware's serial monitor)."""
    args = [f"{name}:" + ",".join(f"{k}={v}" for k, v in pins.items()) for name, pins in chip_pins().items()]
    res = subprocess.run([str(exe), *args], input="\n".join(script) + "\n", capture_output=True,
                         encoding="utf-8", errors="replace", timeout=120)
    assert res.returncode == 0, res.stderr[-2000:]
    return res.stdout.splitlines(), res.stderr.splitlines()


def run_fw(exe: Path, script: list[str]) -> list[str]:
    return run_fw_full(exe, script)[0]


def published(lines: list[str]) -> list[tuple[str, str]]:
    return [tuple(l[4:].split(" ", 1)) for l in lines if l.startswith("PUB ")]


def telemetry(lines: list[str]) -> list[dict]:
    return [json.loads(p) for t, p in published(lines) if t.endswith("/telemetry")]


def bus_stats(lines: list[str]) -> list[dict]:
    return [json.loads(p) for t, p in published(lines) if t.endswith("/bus")]


@pytest.fixture
def cfg42():
    return load_config()


def test_params_h_is_up_to_date(cfg42):
    assert PARAMS_H.read_text(encoding="utf-8") == render(cfg42), "run: python -m wokwi.gen_params"


def test_buffer_size_call_present():
    """§16.1: client.setBufferSize(512) is mandatory in setup()."""
    src = (ROOT / "wokwi/sketch.ino").read_text(encoding="utf-8")
    setup = src[src.index("void setup()"):src.index("void loop()")]
    assert "mqtt.setBufferSize(512)" in setup


def test_loop_sleeps_until_next_step(harness):
    """D-84: loop() sleeps until the next step (Wokwi skips idle time), and the simulation
    steps stay exact: 100 ms each, with no lost or extra steps."""
    src = (ROOT / "wokwi/sketch.ino").read_text(encoding="utf-8")
    assert "delay(wait" in src[src.index("void loop()"):]
    out = run_fw(harness, ["RUN 2.1", "CLOCK", "RUN 3.0", "CLOCK"])
    clocks = [list(map(int, l.split())) for l in out if not l.startswith("PUB")]
    assert clocks[0][1] == 21 and clocks[1][1] == 51            # step = 100 ms, no drift


def test_thermal_field_and_pressure_match_python(harness, cfg42):
    sc = SwarmSim(cfg42, 1).scenario
    pts = [(v.x, v.y) for v in sc.victims] + [(10.0, 20.0), (250.0, 250.0), (499.0, 3.0), (123.4, 456.7)]
    out = run_fw(harness, [f"THERMAL {x} {y}" for x, y in pts] + ["PRESSURE 0", "PRESSURE 1234.5"])
    for (x, y), line in zip(pts, out):
        fw = [float(v) for v in line.split()]
        assert fw == pytest.approx(sc.thermal_view(x, y), abs=2e-3)
    assert float(out[-2]) == pytest.approx(sc.base_pressure_hpa(0.0), abs=1e-3)
    assert float(out[-1]) == pytest.approx(sc.base_pressure_hpa(1234.5), abs=1e-3)


def test_telemetry_schema_status_and_size(harness, cfg42):
    lines = run_fw(harness, ["RUN 3"])
    pubs = published(lines)
    assert (f"{PREFIX}/drone/W1/status", "online") in pubs
    tele = telemetry(lines)
    assert [m["seq"] for m in tele] == list(range(1, 7)) and tele[0]["t"] == 0.5
    py = VirtualDrone(cfg42, "W1", SwarmSim(cfg42, 1).scenario, (25.0, 0.0), 1).telemetry(0.5)

    def shape(d):
        return {k: shape(v) if isinstance(v, dict) else None for k, v in d.items()}
    assert shape(tele[0]) == shape(py)
    assert max(len(p) + len(t) for t, p in pubs) < 512 - 7


def _cell_cmd(cfg):
    wps = cell_path(Grid(cfg), (0, 0), cfg["scenario"]["thermal_fov_radius_m"], cfg["swarm"]["cruise_alt_m"],
                    start_near=(25.0, 0.0))
    return {"cmd": "set_target", "waypoints": wps}, wps


def test_kinematics_match_python(harness, cfg42):
    cmd, wps = _cell_cmd(cfg42)
    out = run_fw(harness, [f"MSG {PREFIX}/drone/W1/cmd {json.dumps(cmd)}",
                           f"MSG {PREFIX}/drone/W1/cmd " + '{"cmd":"set_mode","mode":"SEARCH"}',
                           "RUN 25", "STATE", "RUN 25", "STATE"])
    states = [l.split() for l in out if not l.startswith("PUB")]
    d = VirtualDrone(cfg42, "W1", SwarmSim(cfg42, 1).scenario, (25.0, 0.0), 1)
    d.handle_cmd(cmd)
    clock = SimClock(cfg42["sim"]["dt_s"], fast=True)
    for st in states:
        target = clock.t + 25.0
        while clock.t < target - 1e-9:
            d.step(clock.dt, clock.tick())
        fx, fy, fz, mode = float(st[0]), float(st[1]), float(st[2]), st[3]
        assert np.hypot(fx - d.truth.x, fy - d.truth.y) < 1.5 and abs(fz - d.truth.z) < 0.01
        assert mode == "SEARCH"


def test_faults_via_sim_fault_topic(harness):
    lines = run_fw(harness, [
        "RUN 5",
        f"MSG {PREFIX}/sim/fault " + '{"drone_id":"W1","sensor":"thermal","type":"dropout","duration":2}',
        "RUN 4",
        f"MSG {PREFIX}/sim/fault " + '{"drone_id":"W1","sensor":"all","type":"dropout","duration":2}',
        "RUN 4",
        f"MSG {PREFIX}/sim/fault " + '{"drone_id":"W1","sensor":"baro","type":"stuck"}',
        "RUN 5",
        f"MSG {PREFIX}/sim/fault " + '{"drone_id":"W9","sensor":"gps","type":"bias"}',   # another drone: ignored
        "RUN 1",
    ])
    tele = telemetry(lines)
    th_null = [m["t"] for m in tele if m["thermal"]["t_max"] is None]
    assert th_null == [5.5, 6.0, 6.5]                    # the window [5.0, 7.0), as in Python
    seqs = [m["seq"] for m in tele]
    assert len(seqs) == max(seqs) - 3 and any(b - a == 4 for a, b in zip(seqs, seqs[1:]))   # 9.5, 10.0, 10.5 missing
    stuck = [m["baro"]["alt_m"] for m in tele if m["t"] >= 14.0]
    assert len(set(stuck)) == 1 and len(stuck) >= 8
    assert all(m["gps"]["x"] is not None for m in tele)


def test_potentiometer_injects_baro_anomaly(harness):
    tele = telemetry(run_fw(harness, ["RUN 10", "ADC 4095", "RUN 10"]))
    before = np.mean([m["baro"]["alt_m"] for m in tele if m["t"] <= 10.0])
    after = np.mean([m["baro"]["alt_m"] for m in tele if m["t"] > 11.0])
    assert after - before == pytest.approx(10.0, abs=0.5)


def test_firmware_telemetry_feeds_fdi(harness, cfg42):
    """The firmware's telemetry, processed by FDI: no alarms before the fault, then baro FAULTY."""
    cmd, _ = _cell_cmd(cfg42)
    lines = run_fw(harness, [f"MSG {PREFIX}/drone/W1/cmd {json.dumps(cmd)}", "RUN 40",
                             f"MSG {PREFIX}/sim/fault " + '{"drone_id":"W1","sensor":"baro","type":"bias"}',
                             "RUN 20"])
    fdi = FdiEngine(cfg42)
    changes = []
    for m in telemetry(lines):
        changes += fdi.process(m, m["t"])[1]
    faulty = [(c["sensor"], c["t_detect"]) for c in changes if c["status"] == "FAULTY"]
    assert faulty and all(s == "baro" for s, _ in faulty)
    assert 40.0 <= faulty[0][1] <= 45.0
    assert fdi.output("W1", "baro")["fault_type_est"] == "bias"


# ------------------------------------------------------------------ sensor buses (D-71)

def test_diagram_wires_sensor_buses():
    """The chips and the logic analyzer are wired to the pins the firmware uses."""
    src = (ROOT / "wokwi/sketch.ino").read_text(encoding="utf-8")

    def const(name):
        return int(src.split(f"const int {name} = ", 1)[1].split(";", 1)[0])
    sda, scl = 21, 22
    assert chip_pins() == {
        "gps": {"SIM": const("PIN_SIM_TX"), "TX": const("PIN_GPS_RX")},
        "baro": {"SDA": sda, "SCL": scl, "SIM": const("PIN_SIM_TX")},
        "thermal": {"SCK": const("PIN_SPI_SCK"), "MOSI": const("PIN_SPI_MOSI"), "MISO": const("PIN_SPI_MISO"),
                    "CS": const("PIN_TH_CS"), "SIM": const("PIN_SIM_TX")},
    }
    _, nets = diagram_nets()
    probes = [esp_gpio(nets, f"logic1:D{i}") for i in range(8)]
    assert probes == [sda, scl, const("PIN_SPI_SCK"), const("PIN_SPI_MOSI"), const("PIN_SPI_MISO"),
                      const("PIN_TH_CS"), const("PIN_SIM_TX"), const("PIN_GPS_RX")]
    used = {const(n) for n in ("PIN_TRIG", "PIN_ECHO", "PIN_LED_OK", "PIN_LED_SUSPECT", "PIN_LED_FAULTY", "PIN_POT")}
    assert not used & set(probes)                 # no conflict with the existing peripherals


def test_sensors_read_over_three_buses(harness):
    out, serial = run_fw_full(harness, ["RUN 5.2"])
    assert "baro 0x76: CHIP_ID 0x58 OK" in serial
    tags = {l.split("]")[0] + "]" for l in serial if l.startswith("[")}
    assert tags == {"[HIL>]", "[UART<]", "[I2C]", "[SPI]"}
    assert all(l.endswith("  OK") for l in serial if l.startswith(("[UART<]", "[I2C]", "[SPI]")))
    tele = telemetry(out)
    stats = bus_stats(out)
    assert len(stats) == 1 and stats[0]["t"] == 5.0
    for bus in ("uart", "i2c", "spi"):
        assert stats[0][bus] == {"ok": len(tele), "nodata": 0, "err": 0}
    for m in tele:                                # the pressure read over I2C gives the reported altitude
        p, p0 = m["baro"]["pressure_hpa"], 1013.25
        assert 44330 * (1 - (p / p0) ** (1 / 5.255)) == pytest.approx(m["baro"]["alt_m"], abs=0.02)
        assert m["gps"]["sats"] == 11 and m["thermal"]["t_max"] is not None


def test_dropout_faults_appear_on_the_bus(harness):
    """Dropout: GPS without fix (UART), the barometer no longer ACKs its address (I2C NACK), thermal status 0 (SPI)."""
    script = ["RUN 5.1"]
    for sensor in ("gps", "baro", "thermal"):
        script.append(f"MSG {PREFIX}/sim/fault " + json.dumps({"drone_id": "W1", "sensor": sensor, "type": "dropout",
                                                               "duration": 2}))
    out, serial = run_fw_full(harness, script + ["RUN 5.0"])
    tele = telemetry(out)
    s5, s10 = bus_stats(out)
    lost = [m for m in tele if 5.1 < m["t"] < 7.1]
    assert len(lost) == 4
    assert all(m["gps"]["x"] is None and m["gps"]["sats"] == 0 and m["baro"]["alt_m"] is None
               and m["thermal"]["t_max"] is None for m in lost)
    assert all(m["gps"]["x"] is not None and m["baro"]["alt_m"] is not None for m in tele if m["t"] >= 7.5)
    assert s10["uart"]["nodata"] - s5["uart"]["nodata"] == 4
    assert s10["i2c"]["err"] - s5["i2c"]["err"] == 4
    assert s10["spi"]["nodata"] - s5["spi"]["nodata"] == 4
    assert any("NACK" in l for l in serial if l.startswith("[I2C]"))
    assert any(l.startswith("[UART<] $PSARL,0,,,,,0*") for l in serial)


def test_bus_trace_can_be_turned_off(harness):
    out, serial = run_fw_full(harness, [f"MSG {PREFIX}/drone/W1/cmd " + '{"cmd":"bus_trace","on":false}', "RUN 5.2"])
    assert not [l for l in serial if l.startswith("[")]
    assert bus_stats(out)[0]["trace"] is False and bus_stats(out)[0]["i2c"]["ok"] > 0


def test_sync_time_moves_mission_clock(harness):
    """D-85: sync_time moves the board's mission clock to the swarm's, at a 0.5 s boundary;
    telemetry continues from the new step, with no extra or lost steps."""
    out = run_fw(harness, ["RUN 1.0", f"MSG {PREFIX}/drone/W1/cmd " + '{"cmd":"sync_time","t":900.2}',
                           "RUN 2.0", "CLOCK"])
    ts = [m["t"] for m in telemetry(out)]
    assert ts[:2] == [0.5, 1.0]
    after = [t for t in ts if t > 1.0]
    assert after[0] == pytest.approx(900.5) and after == pytest.approx([900.5 + 0.5 * k for k in range(len(after))])
    assert len(after) == 3                                     # the command is applied at the 1.1 s step, 1.9 s remain


def test_operator_victims_follow_python_world(harness, cfg42):
    """Victims placed from the panel (<prefix>/sim/victim) reach the board too: its thermal field matches
    the Python world after the same add / remove / clear commands, with the same victim ids."""
    import copy
    sim = SwarmSim(cfg42, 1)
    sc = sim.scenario
    base = copy.deepcopy(sc.victims)
    p_add = (120.0, 80.0)
    add = {"cmd": "add", "x": p_add[0], "y": p_add[1], "temp_c": 34.0}
    add_default = {"cmd": "add", "x": 300, "y": 40}                      # integer coords, default temperature
    script = [f"MSG {PREFIX}/sim/victim {json.dumps(add)}", f"MSG {PREFIX}/sim/victim {json.dumps(add_default)}",
              f"THERMAL {p_add[0]} {p_add[1]}", "THERMAL 300 40",
              f"MSG {PREFIX}/sim/victim " + json.dumps({"cmd": "remove", "id": len(base)}),
              f"THERMAL {p_add[0]} {p_add[1]}", "THERMAL 300 40",
              f"MSG {PREFIX}/sim/victim " + json.dumps({"cmd": "clear"}),
              f"THERMAL {base[0].x} {base[0].y}"]
    out = [l for l in run_fw(harness, script) if not l.startswith("PUB")]
    fw = [[float(v) for v in l.split()] for l in out if len(l.split()) == 2]

    lo, hi = cfg42["scenario"]["victim_temp_c"]
    sc.add_victim(*p_add, 34.0)
    sc.add_victim(300.0, 40.0, (lo + hi) / 2.0)
    assert fw[0] == pytest.approx(sc.thermal_view(*p_add), abs=2e-3)
    assert fw[1] == pytest.approx(sc.thermal_view(300.0, 40.0), abs=2e-3)
    assert sc.remove_victim(len(base))                                    # the first added victim
    assert fw[2] == pytest.approx(sc.thermal_view(*p_add), abs=2e-3)
    assert fw[3] == pytest.approx(sc.thermal_view(300.0, 40.0), abs=2e-3)
    sc.victims = []
    assert fw[4] == pytest.approx(sc.thermal_view(base[0].x, base[0].y), abs=2e-3)
    assert fw[0][0] > cfg42["swarm"]["victim_threshold_c"] > fw[2][0]   # seen, then gone
