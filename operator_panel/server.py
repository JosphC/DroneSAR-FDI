"""The operator panel server: a local web page + the MQTT link + starting the simulation (D-77, D-79).

  python -m operator_panel                 # http://localhost:8765, opens in the browser by itself
  python -m operator_panel --port 9000 --no-browser

Routes (the page polls them):
  GET  /api/state                  map, drones, victims, events, simulation and broker state
  GET  /api/packets?since=&cats=&drone=   new MQTT messages (filtered), plus per-category throughput
  GET  /api/history?drone=         a drone's sensor history, next to the ground truth
  GET  /api/logs?since=            output of processes started from the panel
  GET  /api/config, /api/scenarios
  POST /api/sim/start {"n","speed","fdi","scenario"} · /api/sim/stop · /api/broker/start
  POST /api/fault · /api/clear · /api/victim     (see Panel.inject_fault / clear_fault / victim)
"""
from __future__ import annotations

import argparse
import atexit
import copy
import json
import math
import tempfile
import logging
import threading
import time
import webbrowser
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any
from urllib.parse import parse_qs, urlparse

import paho.mqtt.client as mqtt
import yaml

from common import messages
from common.config import load_config, mqtt_prefix, utf8_console
from common.topics import Topics
from operator_panel.live import CATEGORIES, PacketLog, SensorHistory
from operator_panel.runner import SPEEDS, ProcessLog, SimRunner, broker_up, list_scenarios
from operator_panel.state import FAULT_TYPES, PanelState, fault_params

log = logging.getLogger(__name__)
STATIC = Path(__file__).resolve().parent / "static"


class Panel:
    """`mode`: "local" = the broker from config (Mosquitto in Docker); "public" = the Wokwi node's
    broker (`mqtt.wokwi_host`, e.g. HiveMQ), so the board on wokwi.com is in the same system (D-81)."""

    def __init__(self, cfg: dict[str, Any], mode: str = "local"):
        self.base_cfg = cfg
        self.proc_log = ProcessLog()
        self.runner = SimRunner(cfg, self.proc_log)
        self.connected = threading.Event()
        self.client: mqtt.Client | None = None
        self._apply_mode(mode)

    def _apply_mode(self, mode: str) -> None:
        if mode not in ("local", "public"):
            raise ValueError("the broker mode is \"local\" or \"public\"")
        cfg = copy.deepcopy(self.base_cfg)
        self.config_path: str | None = None
        if mode == "public":
            cfg["mqtt"]["host"], cfg["mqtt"]["port"] = cfg["mqtt"]["wokwi_host"], cfg["mqtt"]["wokwi_port"]
            # The board on wokwi.com runs in the browser: slower than real time, and it freezes for several
            # seconds when the browser throttles its tab (pauses of up to ~10 s, with no message lost and the
            # board's own clock stopped too). The link is declared lost only after the same silence the
            # broker allows before firing the Last Will (1.5 × keepalive = 15 s); an explicit `offline`
            # (Last Will or clean stop) still marks it lost immediately.
            silence_s = 1.5 * cfg["mqtt"]["keepalive_s"]
            cfg["fdi"]["timeout"]["missing_msgs"] = max(cfg["fdi"]["timeout"]["missing_msgs"],
                                                        math.ceil(silence_s * cfg["telemetry"]["rate_hz"]))
            # the dispatcher and the drones started from the panel get the same configuration
            p = Path(tempfile.gettempdir()) / "fdi_sar_panel_public.yaml"
            p.write_text(yaml.safe_dump(cfg, allow_unicode=True, sort_keys=False), encoding="utf-8")
            self.config_path = str(p)
        self.mode, self.cfg = mode, cfg
        self.runner.cfg = cfg
        self.prefix = mqtt_prefix(cfg)
        self.topics = Topics(self.prefix)
        self.state = PanelState(cfg, self.topics)
        self.packets = PacketLog(self.prefix)
        self.history = SensorHistory()
        self._broker_ok = (0.0, False)
        self.connected.clear()
        self.client = mqtt.Client(mqtt.CallbackAPIVersion.VERSION2, client_id=f"{self.prefix}/panel-{int(time.time())}")
        self.client.on_connect = self._on_connect
        self.client.on_disconnect = lambda *a: self.connected.clear()
        self.client.on_message = self._on_message
        self.client.reconnect_delay_set(1, 5)

    def set_mode(self, body: dict[str, Any]) -> str:
        mode = body.get("mode")
        if mode == self.mode:
            return f"The broker is already {mode}."
        if self.runner.running():
            self.runner.stop()
        self.stop()
        self._apply_mode(mode)
        self.start()
        m = self.cfg["mqtt"]
        txt = f"The panel now uses the {'public' if mode == 'public' else 'local'} broker {m['host']}:{m['port']}"
        self.proc_log.add("panel", txt)
        return txt

    def _on_connect(self, client, userdata, flags, reason_code, properties):
        if reason_code.is_failure:
            log.error("panel: connection refused: %s", reason_code)
            return
        client.subscribe(self.prefix + "/#", 0)        # everything: for the "MQTT Packets" tab
        self.connected.set()
        self.proc_log.add("panel", f"connected to broker, listening on {self.prefix}/#")

    def _on_message(self, client, userdata, msg) -> None:
        self.packets.add(msg.topic, msg.payload, bool(msg.retain))
        self.state.on_message(msg.topic, msg.payload)
        if msg.topic.endswith("/telemetry") or msg.topic == self.topics.sim_truth():
            try:
                data = json.loads(msg.payload)
            except ValueError:
                return
            if not isinstance(data, dict):
                return
            if msg.topic == self.topics.sim_truth():
                self.history.truth(data)
            elif data.get("drone_id"):
                self.history.telemetry(data["drone_id"], data)

    def start(self) -> None:
        m = self.cfg["mqtt"]
        self.client.connect_async(m["host"], m["port"], keepalive=m["keepalive_s"])
        self.client.loop_start()

    def stop(self) -> None:
        self.client.disconnect()
        self.client.loop_stop()

    def broker_ok(self) -> bool:
        t, ok = self._broker_ok
        if time.time() - t > 2.0:
            ok = self.connected.is_set() or broker_up(self.cfg["mqtt"]["host"], self.cfg["mqtt"]["port"], timeout=1.0)
            self._broker_ok = (time.time(), ok)
        return ok

    def config(self) -> dict[str, Any]:
        sc, sw = self.cfg["scenario"], self.cfg["swarm"]
        return {"area_m": sc["area_m"], "grid_cells": sc["grid_cells"], "fov_m": sc["thermal_fov_radius_m"],
                "threshold_c": sw["victim_threshold_c"], "victim_temp_c": sc["victim_temp_c"],
                "base_xy_m": sw["base_xy_m"], "prefix": self.prefix, "n_drones": sw["n_drones"],
                "broker": f"{self.cfg['mqtt']['host']}:{self.cfg['mqtt']['port']}", "speeds": SPEEDS, "mode": self.mode,
                "public_broker": f"{self.base_cfg['mqtt']['wokwi_host']}:{self.base_cfg['mqtt']['wokwi_port']}",
                "categories": {k: {"label": v[0], "dir": v[1]} for k, v in CATEGORIES.items()},
                "fault_types": FAULT_TYPES, "fault_params": fault_params(self.cfg)}

    # --- commands to the simulator ---
    def _publish(self, topic: str, payload: dict[str, Any]) -> None:
        if not self.connected.is_set():
            raise ValueError("the panel is not connected to the broker")
        self.client.publish(topic, messages.encode(payload), qos=self.cfg["mqtt"]["qos_cmd"])

    def _note(self, txt: str) -> str:
        with self.state.lock:
            self.state.log(txt, "operator")
        return txt

    def inject_fault(self, body: dict[str, Any]) -> str:
        d, s, typ = str(body["drone_id"]), body["sensor"], body["type"]
        if typ not in FAULT_TYPES.get(s, []):
            raise ValueError(f"fault {typ} does not apply to sensor {s}")
        msg: dict[str, Any] = {"drone_id": d, "sensor": s, "type": typ}
        if body.get("params"):
            msg["params"] = {str(k): float(v) for k, v in body["params"].items()}
        if body.get("duration"):
            msg["duration"] = float(body["duration"])
        self._publish(self.topics.sim_fault(), msg)
        extra = [f"{k} = {v:g}" for k, v in msg.get("params", {}).items()]
        if "duration" in msg:
            extra.append(f"for {msg['duration']:g} s")
        return self._note(f"Operator: broke sensor {s} of {d}: {typ}" + (f" ({', '.join(extra)})" if extra else ""))

    def clear_fault(self, body: dict[str, Any]) -> str:
        msg = {"drone_id": str(body["drone_id"]), "cmd": "clear_fault"}
        if body.get("sensor"):
            msg["sensor"] = body["sensor"]
        self._publish(self.topics.sim_fault(), msg)
        return self._note(f"Operator: repaired {body.get('sensor') or 'all sensors'} on {msg['drone_id']}")

    def victim(self, body: dict[str, Any]) -> str:
        cmd = body.get("cmd")
        if cmd == "add":
            msg = {"cmd": "add", "x": float(body["x"]), "y": float(body["y"])}
            if body.get("temp_c") is not None:
                msg["temp_c"] = float(body["temp_c"])
            txt = f"Operator: new victim at ({msg['x']:.0f}, {msg['y']:.0f})"
        elif cmd == "remove":
            msg = {"cmd": "remove", "id": int(body["id"])}
            txt = f"Operator: removed victim #{msg['id']}"
        elif cmd == "clear":
            msg = {"cmd": "clear"}
            txt = "Operator: removed all victims"
        else:
            raise ValueError("unknown victim command")
        self._publish(self.topics.sim_victim(), msg)
        return self._note(txt)

    # --- the simulation ---
    def sim_start(self, body: dict[str, Any]) -> str:
        if not self.broker_ok():
            raise ValueError("the MQTT broker is not running: press \"Start broker\" (Docker Desktop must be open)")
        p = {"n": int(body.get("n", self.cfg["swarm"]["n_drones"])), "speed": float(body.get("speed", 5)),
             "fdi": bool(body.get("fdi", True)), "scenario": body.get("scenario") or None}
        forced = self.mode == "public" and p["speed"] != 1.0
        if forced:
            # The Wokwi board runs in real time (or slower). At 5×, the dispatcher's clock runs
            # 5 times faster: W1's messages arrive every ~9 s of "mission" time, beyond the link
            # timeout, and W1 is withdrawn and held at base, with the link FAULTY (D-83).
            p["speed"] = 1.0
        self.runner.start(**p, config_path=self.config_path)
        txt = (f"Simulation started: {p['n']} drones, speed {p['speed']:g}×, FDI {'on' if p['fdi'] else 'OFF'}"
               + (f", scenario {p['scenario']}" if p["scenario"] else "")
               + (" (on the public broker the speed is always 1×, so the Wokwi board can keep up)" if forced else ""))
        return self._note(txt)

    def sim_stop(self, body: dict[str, Any]) -> str:
        self.runner.stop()
        return self._note("Simulation stopped.")

    def broker_start(self, body: dict[str, Any]) -> str:
        if self.mode != "local":
            raise ValueError("the public broker is not started from here")
        self.runner.start_broker()
        return "Starting the broker (see the Logs tab)…"


def make_handler(panel: Panel):
    class Handler(BaseHTTPRequestHandler):
        def log_message(self, fmt, *args):   # no console noise on every request
            pass

        def _send(self, code: int, body: bytes, ctype: str) -> None:
            self.send_response(code)
            self.send_header("Content-Type", ctype)
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(body)

        def _json(self, code: int, data: Any) -> None:
            self._send(code, json.dumps(data, ensure_ascii=False).encode("utf-8"), "application/json; charset=utf-8")

        def do_GET(self):
            u = urlparse(self.path)
            q = {k: v[0] for k, v in parse_qs(u.query).items()}
            try:
                if u.path in ("/", "/index.html"):
                    self._send(200, (STATIC / "index.html").read_bytes(), "text/html; charset=utf-8")
                elif u.path == "/api/state":
                    self._json(200, {**panel.state.snapshot(), "mqtt": panel.connected.is_set(),
                                     "broker": panel.broker_ok(), "sim": panel.runner.status(), "mode": panel.mode,
                                     "broker_addr": f"{panel.cfg['mqtt']['host']}:{panel.cfg['mqtt']['port']}",
                                     "rates": panel.packets.rates()})
                elif u.path == "/api/packets":
                    cats = set(q["cats"].split(",")) if q.get("cats") else None
                    self._json(200, panel.packets.since(int(q.get("since", 0)), cats, q.get("drone") or None))
                elif u.path == "/api/history":
                    self._json(200, {"drone": q.get("drone"), "points": panel.history.get(q.get("drone", ""))})
                elif u.path == "/api/logs":
                    self._json(200, panel.proc_log.since(int(q.get("since", 0))))
                elif u.path == "/api/config":
                    self._json(200, panel.config())
                elif u.path == "/api/scenarios":
                    self._json(200, list_scenarios())
                else:
                    self._send(404, b"not found", "text/plain")
            except ValueError as e:
                self._json(400, {"ok": False, "error": str(e)})

        def do_POST(self):
            # application/json only: a simple form on another site (text/plain, no
            # CORS preflight) cannot send commands to the panel on localhost.
            if self.headers.get("Content-Type", "").split(";")[0].strip() != "application/json":
                return self._json(415, {"ok": False, "error": "Content-Type must be application/json"})
            try:
                n = int(self.headers.get("Content-Length", "0"))
                body = json.loads(self.rfile.read(n) or b"{}")
                route = {"/api/fault": panel.inject_fault, "/api/clear": panel.clear_fault,
                         "/api/victim": panel.victim, "/api/sim/start": panel.sim_start,
                         "/api/sim/stop": panel.sim_stop, "/api/broker/start": panel.broker_start,
                         "/api/broker/mode": panel.set_mode}.get(self.path)
                if route is None:
                    return self._send(404, b"not found", "text/plain")
                self._json(200, {"ok": True, "text": route(body)})
            except (KeyError, TypeError, ValueError) as e:
                self._json(400, {"ok": False, "error": str(e)})

    return Handler


def main() -> None:
    ap = argparse.ArgumentParser(description="FDI-SAR operator panel")
    ap.add_argument("--config", default=None)
    ap.add_argument("--port", type=int, default=8765)
    ap.add_argument("--no-browser", action="store_true")
    ap.add_argument("--broker", choices=["local", "public"], default="local",
                    help="public = the Wokwi node's broker (mqtt.wokwi_host), for the board on wokwi.com")
    args = ap.parse_args()
    utf8_console()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    cfg = load_config(args.config)
    panel = Panel(cfg, args.broker)
    atexit.register(panel.runner.stop)           # don't leave orphan processes
    panel.start()
    server = ThreadingHTTPServer(("127.0.0.1", args.port), make_handler(panel))
    url = f"http://localhost:{args.port}"
    log.info("operator panel: %s (broker %s:%s, prefix %s)", url, panel.cfg["mqtt"]["host"],
             panel.cfg["mqtt"]["port"], panel.prefix)
    if not args.no_browser:
        threading.Timer(0.8, lambda: webbrowser.open(url)).start()
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()
        panel.runner.stop()
        panel.stop()


if __name__ == "__main__":
    main()
