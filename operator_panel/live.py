"""Everything shown live in the panel, apart from the map:

  PacketLog      every MQTT message under <prefix>/# (telemetry, commands, FDI states, plan,
                 status, operator commands, the simulator's ground truth, the Wokwi buses),
                 with category, direction, readable summary and full content.
  SensorHistory  per-drone history of sensor values, next to the ground truth (for plots).
"""
from __future__ import annotations

import json
import threading
import time
from collections import deque
from typing import Any

# category → (label, direction)
CATEGORIES = {
    "telemetry": ("telemetry", "drone → tower"),
    "cmd": ("command", "tower → drone"),
    "status": ("status", "drone → all"),
    "fdi": ("FDI state", "tower → all"),
    "plan": ("swarm plan", "tower → all"),
    "operator": ("operator", "panel → simulator"),
    "truth": ("ground truth", "simulator → panel"),
    "bus": ("buses", "ESP32 board → monitor"),
    "other": ("other", ""),
}
MAX_PAYLOAD_CHARS = 6000


def categorize(prefix: str, topic: str) -> tuple[str, str | None]:
    """(category, drone) from a <prefix>/... topic"""
    rest = topic[len(prefix) + 1:] if topic.startswith(prefix + "/") else topic
    p = rest.split("/")
    if len(p) == 3 and p[0] == "drone":
        return {"telemetry": "telemetry", "cmd": "cmd", "status": "status", "bus": "bus"}.get(p[2], "other"), p[1]
    if len(p) == 3 and p[0] == "fdi" and p[2] == "state":
        return "fdi", p[1]
    if rest == "swarm/plan":
        return "plan", None
    if rest in ("sim/fault", "sim/victim"):
        return "operator", None
    if rest == "sim/truth":
        return "truth", None
    return "other", None


def _n(v: Any, nd: int = 1) -> str:
    return "–" if v is None else f"{v:.{nd}f}" if isinstance(v, (int, float)) else str(v)


def summarize(cat: str, data: Any, drone: str | None) -> str:
    """A readable line about the message content."""
    if not isinstance(data, dict):
        return str(data)[:200]
    try:
        if cat == "telemetry":
            g, b, th, v = data["gps"], data["baro"], data["thermal"], data["cmd_vel"]
            return (f"t={_n(data['t'])} seq={data['seq']} {data['mode']} · GPS ({_n(g['x'])}, {_n(g['y'])}) alt {_n(g['alt_m'])} m"
                    f" · baro {_n(b['alt_m'], 2)} m ({_n(b['pressure_hpa'], 2)} hPa) · camera max {_n(th['t_max'])} °C"
                    f" mean {_n(th['t_mean'])} °C · vz {_n(v['vz'])} m/s · battery {_n(data['battery_pct'], 0)}%")
        if cat == "cmd":
            c = data.get("cmd")
            if c == "set_target":
                wps = data.get("waypoints") or [data]
                return f"set_target: {len(wps)} points, first ({_n(wps[0].get('x'), 0)}, {_n(wps[0].get('y'), 0)}, z {_n(wps[0].get('z', 30), 0)})"
            if c == "set_mode":
                return f"set_mode → {data.get('mode')}"
            return json.dumps(data, ensure_ascii=False)[:200]
        if cat == "fdi":
            bad = [f"{s} {v['status']}" + (f" ({v.get('type')})" if v.get("type") else "")
                   for s, v in data.items() if isinstance(v, dict) and v.get("status") not in (None, "OK")]
            return "all sensors OK" if not bad else ", ".join(bad)
        if cat == "plan":
            vs = data.get("victims", [])
            conf = sum(1 for v in vs if v.get("status") == "confirmed")
            ag = data.get("agents", {})
            return (f"coverage {_n(100 * data.get('coverage', 0), 0)}% · {len(ag)} drones"
                    f" · victims: {conf} confirmed, {len(vs) - conf} other reports")
        if cat == "truth":
            vs = data.get("victims", [])
            seen = sum(1 for v in vs if v.get("first_seen"))
            return f"t={_n(data.get('t'))} · {len(data.get('drones', {}))} drones · {len(vs)} real victims, {seen} seen by a camera"
        if cat == "bus":
            return " · ".join(f"{k.upper()} ok {data[k].get('ok')} nodata {data[k].get('nodata')} err {data[k].get('err')}"
                              for k in ("uart", "i2c", "spi") if isinstance(data.get(k), dict))
        return json.dumps(data, ensure_ascii=False)[:200]
    except (KeyError, TypeError, ValueError):
        return json.dumps(data, ensure_ascii=False)[:200]


class PacketLog:
    def __init__(self, prefix: str, maxlen: int = 5000):
        self.prefix = prefix
        self.lock = threading.Lock()
        self.items: deque[dict[str, Any]] = deque(maxlen=maxlen)
        self.seq = 0
        self._rate: deque[tuple[float, str, int]] = deque(maxlen=20000)   # (wall, cat, bytes)

    def add(self, topic: str, payload: bytes, retained: bool = False) -> None:
        cat, drone = categorize(self.prefix, topic)
        text = payload.decode("utf-8", "replace")
        try:
            data = json.loads(text) if text else None
        except ValueError:
            data = text
        now = time.time()
        with self.lock:
            self.seq += 1
            self.items.append({"seq": self.seq, "wall": now, "topic": topic, "cat": cat, "drone": drone,
                               "dir": CATEGORIES[cat][1], "size": len(payload), "retained": retained,
                               "summary": summarize(cat, data, drone), "payload": text[:MAX_PAYLOAD_CHARS]})
            self._rate.append((now, cat, len(payload)))

    def since(self, seq: int, cats: set[str] | None = None, drone: str | None = None,
              limit: int = 800) -> dict[str, Any]:
        with self.lock:
            out = [p for p in self.items if p["seq"] > seq and (not cats or p["cat"] in cats)
                   and (not drone or p["drone"] == drone)]
            last = self.seq
        return {"packets": out[-limit:], "last": last}

    def rates(self, window_s: float = 5.0) -> dict[str, Any]:
        now = time.time()
        with self.lock:
            recent = [r for r in self._rate if now - r[0] <= window_s]
        per: dict[str, float] = {}
        for _, cat, _ in recent:
            per[cat] = per.get(cat, 0) + 1 / window_s
        return {"per_s": {k: round(v, 1) for k, v in per.items()},
                "total_per_s": round(len(recent) / window_s, 1),
                "kbytes_per_s": round(sum(r[2] for r in recent) / window_s / 1024, 1)}


class SensorHistory:
    """Per drone: reported values next to the ground truth, at the same times t."""

    def __init__(self, maxlen: int = 900):
        self.lock = threading.Lock()
        self.maxlen = maxlen
        self.data: dict[str, deque[dict[str, Any]]] = {}
        self._last_tel: dict[str, dict[str, Any]] = {}
        self._truth_ids: set[str] = set()

    def telemetry(self, drone: str, msg: dict[str, Any]) -> None:
        with self.lock:
            self._last_tel[drone] = msg
            if drone not in self._truth_ids:
                # No ground truth for this drone (the Wokwi board is not in the Python simulator): its charts
                # are built from its own telemetry, without the true altitude and the GPS error.
                self._from_telemetry(drone, msg)

    def _from_telemetry(self, drone: str, m: dict[str, Any]) -> None:
        t = m.get("t")
        if t is None:
            return
        d = self.data.setdefault(drone, deque(maxlen=self.maxlen))
        if d and t < d[-1]["t"] - 1:
            d.clear()                                         # the board restarted at t = 0
        g, b, th = m.get("gps") or {}, m.get("baro") or {}, m.get("thermal") or {}
        d.append({"t": t, "z": None, "gps_alt": g.get("alt_m"), "baro_alt": b.get("alt_m"),
                  "t_max": th.get("t_max"), "t_mean": th.get("t_mean"), "gps_err": None,
                  "battery": m.get("battery_pct"), "faults": [], "src": "tel"})

    def truth(self, truth: dict[str, Any]) -> None:
        t = truth.get("t")
        with self.lock:
            new_ids = set(truth.get("drones", {})) - self._truth_ids
            self._truth_ids = set(truth.get("drones", {}))
            for did in new_ids:
                # a simulated drone's first message may arrive before the first truth: drop those stand-ins
                if did in self.data:
                    kept = [p for p in self.data[did] if p.get("src") != "tel"]
                    self.data[did] = deque(kept, maxlen=self.maxlen)
            sim = [self.data[d] for d in self._truth_ids if d in self.data]   # the board keeps its own clock
            if t is not None and any(d and d[-1]["t"] > t + 1 for d in sim):
                for d in self._truth_ids:                     # simulation restarted
                    self.data.pop(d, None)
            for did, tr in truth.get("drones", {}).items():
                m = self._last_tel.get(did)
                if m is None or abs(m.get("t", -1) - t) > 1e-6:   # message suppressed (dropout) or out of sync
                    m = None
                g = (m or {}).get("gps") or {}
                b = (m or {}).get("baro") or {}
                th = (m or {}).get("thermal") or {}
                err = None
                if g.get("x") is not None:
                    err = ((g["x"] - tr["x"]) ** 2 + (g["y"] - tr["y"]) ** 2) ** 0.5
                self.data.setdefault(did, deque(maxlen=self.maxlen)).append({
                    "t": t, "z": tr["z"], "gps_alt": g.get("alt_m"), "baro_alt": b.get("alt_m"),
                    "t_max": th.get("t_max"), "t_mean": th.get("t_mean"), "gps_err": None if err is None else round(err, 2),
                    "battery": (m or {}).get("battery_pct"), "faults": [f["sensor"] + ":" + f["type"] for f in tr.get("faults", [])]})

    def get(self, drone: str) -> list[dict[str, Any]]:
        with self.lock:
            return list(self.data.get(drone, []))
