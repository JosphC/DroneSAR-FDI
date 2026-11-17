"""MQTT connection of a virtual drone: telemetry, retained status + Last Will, commands (§7)."""
from __future__ import annotations

import logging
import threading
from typing import Any, Callable

import paho.mqtt.client as mqtt

from common import messages
from common.config import mqtt_prefix
from common.topics import Topics

log = logging.getLogger(__name__)

CmdHandler = Callable[[dict[str, Any]], None]


class DroneMqttNode:
    def __init__(self, cfg: dict[str, Any], drone_id: str, on_cmd: CmdHandler | None = None):
        self.cfg = cfg
        self.drone_id = drone_id
        self.on_cmd = on_cmd
        self.topics = Topics(mqtt_prefix(cfg))
        self.connected = threading.Event()
        m = cfg["mqtt"]

        # unique client_id per prefix: the broker disconnects a client when another one connects with
        # the same id (another swarm on the same broker, the tests, a public broker).
        self.client = mqtt.Client(mqtt.CallbackAPIVersion.VERSION2,
                                  client_id=f"{mqtt_prefix(cfg)}/drone-{drone_id}")
        self.client.will_set(self.topics.status(drone_id), messages.STATUS_OFFLINE,
                             qos=m["qos_cmd"], retain=True)
        self.client.reconnect_delay_set(m["reconnect_min_delay_s"], m["reconnect_max_delay_s"])
        self.client.on_connect = self._on_connect
        self.client.on_disconnect = self._on_disconnect
        self.client.on_message = self._on_message

    def start(self, timeout_s: float = 5.0) -> None:
        self.begin()
        self.wait(timeout_s)

    def begin(self) -> None:
        """Starts connecting without waiting (so several drones can connect in parallel)."""
        m = self.cfg["mqtt"]
        self.client.connect_async(m["host"], m["port"], keepalive=m["keepalive_s"])
        self.client.loop_start()

    def wait(self, timeout_s: float) -> None:
        if not self.connected.wait(timeout_s):
            m = self.cfg["mqtt"]
            self.client.loop_stop()
            raise ConnectionError(f"{self.drone_id}: could not connect to {m['host']}:{m['port']}")

    def stop(self) -> None:
        """Clean shutdown: explicit offline status (Last Will only covers crashes)."""
        info = self.client.publish(self.topics.status(self.drone_id), messages.STATUS_OFFLINE,
                                   qos=self.cfg["mqtt"]["qos_cmd"], retain=True)
        info.wait_for_publish(timeout=2.0)
        self.client.disconnect()
        self.client.loop_stop()

    def publish_telemetry(self, msg: dict[str, Any]) -> None:
        self.client.publish(self.topics.telemetry(self.drone_id), messages.encode(msg),
                            qos=self.cfg["mqtt"]["qos_telemetry"])

    def _on_connect(self, client, userdata, flags, reason_code, properties):
        if reason_code.is_failure:
            log.error("%s: connection refused: %s", self.drone_id, reason_code)
            return
        m = self.cfg["mqtt"]
        client.subscribe([(self.topics.cmd(self.drone_id), m["qos_cmd"]),
                          (self.topics.sim_fault(), m["qos_cmd"])])
        client.publish(self.topics.status(self.drone_id), messages.STATUS_ONLINE,
                       qos=m["qos_cmd"], retain=True)
        self.connected.set()
        log.info("%s: connected", self.drone_id)

    def _on_disconnect(self, client, userdata, flags, reason_code, properties):
        self.connected.clear()
        log.info("%s: disconnected (%s)", self.drone_id, reason_code)

    def _on_message(self, client, userdata, msg):
        try:
            cmd = messages.decode(msg.payload)
        except ValueError:
            log.warning("%s: invalid JSON command ignored", self.drone_id)
            return
        if msg.topic == self.topics.sim_fault():
            # Shared operator → simulator topic: each drone filters its own faults.
            if cmd.get("drone_id") != self.drone_id:
                return
            cmd.setdefault("cmd", "inject_fault")
        if self.on_cmd:
            self.on_cmd(cmd)


class SimOperatorLink:
    """The simulator's link to the operator panel: receives victim commands
    (`sim/victim`) and publishes the ground truth (`sim/truth`). Not tied to any drone."""

    def __init__(self, cfg: dict[str, Any], on_victim_cmd: CmdHandler):
        self.cfg = cfg
        self.topics = Topics(mqtt_prefix(cfg))
        self.on_victim_cmd = on_victim_cmd
        self.connected = threading.Event()
        m = cfg["mqtt"]
        self.client = mqtt.Client(mqtt.CallbackAPIVersion.VERSION2, client_id=f"{mqtt_prefix(cfg)}/sim-operator")
        self.client.reconnect_delay_set(m["reconnect_min_delay_s"], m["reconnect_max_delay_s"])
        self.client.on_connect = self._on_connect
        self.client.on_message = self._on_message

    def start(self, timeout_s: float = 5.0) -> None:
        m = self.cfg["mqtt"]
        self.client.connect_async(m["host"], m["port"], keepalive=m["keepalive_s"])
        self.client.loop_start()
        if not self.connected.wait(timeout_s):
            self.client.loop_stop()
            raise ConnectionError(f"sim-operator: could not connect to {m['host']}:{m['port']}")

    def stop(self) -> None:
        self.client.disconnect()
        self.client.loop_stop()

    def publish_truth(self, truth: dict[str, Any]) -> None:
        if self.connected.is_set():
            self.client.publish(self.topics.sim_truth(), messages.encode(truth), qos=0)

    def _on_connect(self, client, userdata, flags, reason_code, properties):
        if reason_code.is_failure:
            log.error("sim-operator: connection refused: %s", reason_code)
            return
        client.subscribe(self.topics.sim_victim(), self.cfg["mqtt"]["qos_cmd"])
        self.connected.set()

    def _on_message(self, client, userdata, msg):
        try:
            self.on_victim_cmd(messages.decode(msg.payload))
        except ValueError:
            log.warning("sim-operator: invalid JSON command ignored")
