"""Live monitor of the Wokwi node's sensor buses, over MQTT (D-72).

Every 5 s the firmware publishes the per-bus counters on <prefix>/drone/<id>/bus:
  ok     – measurements received correctly
  nodata – correct protocol, but the sensor has no data (GPS without fix, thermal status 0, baro without a measurement)
  err    – communication errors (I2C NACK, SPI CRC, NMEA checksum, UART timeout)
The monitor shows the counters and the difference from the previous report; any new error is flagged.

Run:  python -m wokwi.bus_monitor              (broker and prefix from config.yaml)
      mosquitto_pub ... -t '<prefix>/drone/W1/cmd' -m '{"cmd":"bus_trace","on":false}'
          stops the transaction log on the serial monitor
"""
from __future__ import annotations

import json
import time

from common.config import load_config, mqtt_prefix, utf8_console
from common.topics import Topics

BUSES = (("uart", "UART/GPS"), ("i2c", "I2C/baro"), ("spi", "SPI/thermal"))


def format_stats(cur: dict, prev: dict | None = None) -> str:
    parts = []
    for key, label in BUSES:
        c = cur.get(key, {})
        p = (prev or {}).get(key, {})
        d = {k: c.get(k, 0) - p.get(k, 0) for k in ("ok", "nodata", "err")}
        flag = "  <-- ERRORS" if prev is not None and d["err"] > 0 else ""
        parts.append(f"{label:11} ok {c.get('ok', 0):6} (+{d['ok']})  nodata {c.get('nodata', 0):4} (+{d['nodata']})"
                     f"  err {c.get('err', 0):4} (+{d['err']}){flag}")
    return f"[{cur.get('drone_id', '?')} t={cur.get('t', 0):.1f}]\n  " + "\n  ".join(parts)


def main() -> None:
    import paho.mqtt.client as mqtt
    utf8_console()
    cfg = load_config()
    topics = Topics(mqtt_prefix(cfg))
    last: dict[str, dict] = {}

    def on_message(client, userdata, msg):
        try:
            cur = json.loads(msg.payload)
        except ValueError:
            return
        drone = cur.get("drone_id", "?")
        print(format_stats(cur, last.get(drone)), flush=True)
        last[drone] = cur

    client = mqtt.Client(mqtt.CallbackAPIVersion.VERSION2, client_id=f"bus-monitor-{int(time.time())}")
    client.on_message = on_message
    client.connect(cfg["mqtt"]["host"], cfg["mqtt"]["port"])
    client.subscribe(topics.bus("+"), 0)
    print(f"listening on {topics.bus('+')} at {cfg['mqtt']['host']}:{cfg['mqtt']['port']}", flush=True)
    client.loop_forever()


if __name__ == "__main__":
    main()
