"""The dispatcher's MQTT client: subscriptions, parsing, reconnection, sending commands (§3.3, §7)."""
from __future__ import annotations

import logging
import threading
from typing import Any, Callable

import paho.mqtt.client as mqtt

from common import messages
from common.config import mqtt_prefix
from common.topics import Topics

log = logging.getLogger(__name__)

TelemetryHandler = Callable[[dict[str, Any]], None]
StatusHandler = Callable[[str, str], None]


class DispatcherMqttClient:
    def __init__(self, cfg: dict[str, Any], on_telemetry: TelemetryHandler | None = None,
                 on_status: StatusHandler | None = None, client_id: str = "dispatcher"):
        self.cfg = cfg
        self.topics = Topics(mqtt_prefix(cfg))
        self.on_telemetry = on_telemetry
        self.on_status = on_status
        self.connected = threading.Event()
        m = cfg["mqtt"]

        # prefixed: two dispatchers with the same id on the same broker would disconnect each other
        self.client = mqtt.Client(mqtt.CallbackAPIVersion.VERSION2, client_id=f"{mqtt_prefix(cfg)}/{client_id}")
        self.client.reconnect_delay_set(m["reconnect_min_delay_s"], m["reconnect_max_delay_s"])
        self.client.on_connect = self._on_connect
        self.client.on_disconnect = self._on_disconnect
        self.client.message_callback_add(self.topics.telemetry("+"), self._on_telemetry)
        self.client.message_callback_add(self.topics.status("+"), self._on_status)

    def start(self, timeout_s: float = 20.0) -> None:     # a public broker can be slow to respond
        m = self.cfg["mqtt"]
        self.client.connect_async(m["host"], m["port"], keepalive=m["keepalive_s"])
        self.client.loop_start()
        if not self.connected.wait(timeout_s):
            self.client.loop_stop()
            raise ConnectionError(f"dispatcher: could not connect to {m['host']}:{m['port']}")

    def stop(self) -> None:
        self.client.disconnect()
        self.client.loop_stop()

    def send_cmd(self, drone_id: str, cmd: dict[str, Any]) -> None:
        self.client.publish(self.topics.cmd(drone_id), messages.encode(cmd), qos=self.cfg["mqtt"]["qos_cmd"])

    def publish_fdi(self, drone_id: str, state: dict[str, Any]) -> None:
        self.client.publish(self.topics.fdi_state(drone_id), messages.encode(state),
                            qos=self.cfg["mqtt"]["qos_fdi"], retain=True)

    def publish_plan(self, plan: dict[str, Any]) -> None:
        self.client.publish(self.topics.swarm_plan(), messages.encode(plan), qos=self.cfg["mqtt"]["qos_fdi"], retain=True)

    def _on_connect(self, client, userdata, flags, reason_code, properties):
        if reason_code.is_failure:
            log.error("dispatcher: connection refused: %s", reason_code)
            return
        # Re-subscribe on every (re)connection.
        client.subscribe([(self.topics.telemetry("+"), self.cfg["mqtt"]["qos_telemetry"]),
                          (self.topics.status("+"), self.cfg["mqtt"]["qos_cmd"])])
        self.connected.set()
        log.info("dispatcher: connected to broker, prefix %s", self.topics.prefix)

    def _on_disconnect(self, client, userdata, flags, reason_code, properties):
        self.connected.clear()
        if reason_code.is_failure:
            log.warning("dispatcher: connection lost (%s), retrying automatically", reason_code)
        else:
            log.info("dispatcher: disconnected")

    def _on_telemetry(self, client, userdata, msg):
        try:
            data = messages.decode(msg.payload)
            messages.validate_telemetry(data)
        except ValueError as e:
            log.warning("invalid telemetry on %s: %s", msg.topic, e)
            return
        if self.on_telemetry:
            self.on_telemetry(data)

    def _on_status(self, client, userdata, msg):
        drone_id = self.topics.drone_id_from(msg.topic)
        if drone_id and self.on_status:
            self.on_status(drone_id, msg.payload.decode("utf-8", errors="replace"))
