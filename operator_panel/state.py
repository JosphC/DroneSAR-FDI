"""The operator panel state and the explanations for victims.

The panel is "the operator's view": it sees both what the dispatcher sees (the plan, FDI state,
telemetry) and the simulator's ground truth (`sim/truth`: the real victims and what each
drone's camera reported when it passed over them). From the two it tells, for each
real victim, whether it was found, is being verified, was missed (by whom and why) or
no camera has been above it yet.
"""
from __future__ import annotations

import json
import math
import threading
import time
from collections import deque
from typing import Any

from common.topics import Topics

MATCH_RADIUS_M = 15.0          # a dispatcher victim "is" a real victim if it is within ≤ this distance (as in the evaluation)
BAD = ("SUSPECT", "FAULTY", "RECOVERING")
SENSORS = ("gps", "baro", "thermal", "link")

# The fault types valid for each sensor (as in drone_sim.faults.APPLICABLE) and the main parameter.
FAULT_TYPES = {
    "gps": ["bias", "jump", "drift", "stuck", "noise", "spike", "dropout"],
    "baro": ["bias", "drift", "stuck", "noise", "spike", "scale", "dropout"],
    "thermal": ["bias", "drift", "stuck", "noise", "spike", "scale", "dropout"],
    "all": ["dropout"],
}


def fault_params(cfg: dict[str, Any]) -> dict[str, dict[str, Any]]:
    """The main parameter of each type, with the default value from config, per sensor."""
    f = cfg["faults"]
    out: dict[str, dict[str, Any]] = {}
    for s in ("gps", "baro", "thermal"):
        out[s] = {
            "bias": {"name": "offset", "label": "offset", "unit": {"gps": "m", "baro": "m", "thermal": "°C"}[s],
                     "default": f["bias_default"][s]},
            "jump": {"name": "offset", "label": "jump", "unit": "m", "default": f["jump_default_m"]},
            "drift": {"name": "rate", "label": "drift rate",
                      "unit": {"gps": "m/s", "baro": "m/s", "thermal": "°C/s"}[s], "default": f["drift_rate_default"][s]},
            "scale": {"name": "factor", "label": "factor", "unit": "×", "default": f["scale_default"]},
            "spike": {"name": "magnitude", "label": "spike size",
                      "unit": {"gps": "m", "baro": "m", "thermal": "°C"}[s], "default": f["spike_magnitude"][s]},
        }
    return out


def _fmt(v: float | None, nd: int = 1) -> str:
    return "–" if v is None else f"{v:.{nd}f}"


def explain_victims(truth: dict[str, Any] | None, plan: dict[str, Any] | None,
                    fdi: dict[str, dict[str, Any]]) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """(real victims with state and explanation, false alarms of the dispatcher)."""
    if not truth:
        return [], []
    thr = truth.get("threshold_c", 26.0)
    fov = truth.get("fov_m", 10.0)
    found = [v for v in (plan or {}).get("victims", []) if v.get("status") != "rejected"]
    rejected = [v for v in (plan or {}).get("victims", []) if v.get("status") == "rejected"]

    def near(lst: list[dict[str, Any]], x: float, y: float) -> dict[str, Any] | None:
        best = min(lst, key=lambda c: math.dist((c["x"], c["y"]), (x, y)), default=None)
        return best if best is not None and math.dist((best["x"], best["y"]), (x, y)) <= MATCH_RADIUS_M else None

    def thermal_status(d: str) -> str:
        return (fdi.get(d, {}).get("thermal") or {}).get("status", "OK")

    out = []
    for v in truth.get("victims", []):
        x, y = v["x"], v["y"]
        passes = v.get("passes", [])
        seen = [p for p in passes if p["seen"]]
        missed = [p for p in passes if not p["seen"] and p.get("t_out") is not None]
        c = near(found, x, y)
        if c and c["status"] == "confirmed":
            status = "gasita"
            # no confirmation time: live, the dispatcher's clock is not the simulation clock (D-74)
            text = (f"Found: reported by one camera and confirmed by a second drone"
                    f" ({' and '.join(c['drones'])}).")
        elif c:
            status = "verificare"
            text = (f"Reported by {' and '.join(c['drones'])}. The control tower is sending a second drone"
                    " to verify it: a victim is confirmed only if two different drones see it.")
        elif near(rejected, x, y):
            status = "respinsa"
            text = "Reported, but the drone sent to verify found no heat, so the tower rejected it."
        elif seen:
            p = seen[-1]
            st = thermal_status(p["drone_id"])
            if st in BAD:
                status = "ignorata"
                text = (f"{p['drone_id']}'s camera reported {_fmt(p['max_reported'])} °C above it, but the tower"
                        f" considers {p['drone_id']}'s camera faulty ({st}) and ignored its readings."
                        " Another drone will search the area again.")
            else:
                status = "verificare"
                text = (f"{p['drone_id']}'s camera just reported {_fmt(p['max_reported'])} °C"
                        f" (above the {_fmt(thr, 0)} °C threshold). The tower records it as a possible victim.")
        elif missed:
            p = missed[-1]
            who = f"{p['drone_id']} passed {_fmt(p['min_dist'])} m from it"
            if p["no_data"] >= p["samples"]:
                why = "the camera sent no values (dropout)"
            elif p["faults"]:
                why = (f"the camera was broken ({', '.join(p['faults'])}) and reported only"
                       f" {_fmt(p['max_reported'])} °C, below the {_fmt(thr, 0)} °C threshold")
            else:
                why = f"the camera reported only {_fmt(p['max_reported'])} °C, below the {_fmt(thr, 0)} °C threshold"
            status = "ratata"
            text = f"Missed: {who}, but {why}."
            if thermal_status(p["drone_id"]) == "FAULTY":
                text += f" The tower caught {p['drone_id']}'s camera fault, so the area will be searched again."
            else:
                text += " The tower doesn't know yet: the square shows as \"searched\"."
        else:
            status = "nevazuta"
            text = f"Not seen yet: no camera has passed within {_fmt(fov, 0)} m of it."
        out.append({**v, "status": status, "text": text})

    false_alarms = []
    for c in found:
        if not any(math.dist((c["x"], c["y"]), (v["x"], v["y"])) <= MATCH_RADIUS_M for v in truth.get("victims", [])):
            false_alarms.append({**c, "text": (f"The tower reported a victim at ({_fmt(c['x'], 0)}, {_fmt(c['y'], 0)}),"
                                               f" but nobody is there (reported by {' and '.join(c['drones'])}).")})
    return out, false_alarms


class PanelState:
    """The latest relevant MQTT messages + an event log, read thread-safely by the web server."""

    def __init__(self, cfg: dict[str, Any], topics: Topics):
        self.cfg = cfg
        self.topics = topics
        self.lock = threading.Lock()
        self.plan: dict[str, Any] | None = None
        self.truth: dict[str, Any] | None = None
        self.fdi: dict[str, dict[str, Any]] = {}
        self.telemetry: dict[str, dict[str, Any]] = {}
        self.status: dict[str, str] = {}
        self.events: deque[dict[str, Any]] = deque(maxlen=60)
        self._victim_status: dict[int, str] = {}
        self._rx: dict[str, dict[str, Any]] = {}       # drone → last seq, lost messages, arrival time
        # The Wokwi node is an external board: it stays listed even while offline or before it has sent
        # anything (its retained status is enough), placed at its last known position or else at its base.
        wk, spacing = cfg["wokwi"], cfg["swarm"]["start_spacing_m"]
        self.wokwi_base = {d: [wk["base_xy_m"][0] + i * spacing, wk["base_xy_m"][1]]
                           for i, d in enumerate(wk["drone_ids"])}

    def now(self) -> float | None:
        return None if self.truth is None else self.truth.get("t")

    def log(self, text: str, kind: str = "info") -> None:
        self.events.appendleft({"t": self.now(), "kind": kind, "text": text})

    def on_message(self, topic: str, payload: bytes) -> None:
        try:
            data = json.loads(payload.decode("utf-8")) if payload else None
        except ValueError:
            data = payload.decode("utf-8", "replace")
        tp = self.topics
        with self.lock:
            if topic == tp.sim_truth():
                if self.truth is not None and isinstance(data, dict) and data.get("t", 0) < self.truth.get("t", 0) - 1:
                    # the simulator restarted: the log and victim states belong to the old run
                    self.events.clear()
                    self._victim_status.clear()
                    self.telemetry.clear()
                    self._rx.clear()
                    self.log("New simulation started.")
                self.truth = data
                self._track_victims()
            elif topic == tp.swarm_plan():
                self.plan = data
            elif topic.endswith("/telemetry"):
                d = tp.drone_id_from(topic)
                if d and isinstance(data, dict):
                    rx = self._rx.setdefault(d, {"seq": None, "lost": 0, "wall": 0.0})
                    seq = data.get("seq")
                    if isinstance(seq, int):
                        if rx["seq"] is not None and seq > rx["seq"] + 1:
                            rx["lost"] += seq - rx["seq"] - 1
                        elif rx["seq"] is not None and seq <= rx["seq"]:
                            rx["lost"] = 0                  # drone restarted: seq starts over
                        rx["seq"] = seq
                    rx["wall"] = time.time()
                    self.telemetry[d] = data
            elif topic.endswith("/state") and "/fdi/" in topic:
                d = tp.drone_id_from(topic)
                if d and isinstance(data, dict):
                    old = self.fdi.get(d, {})
                    for s in SENSORS:
                        new_st = (data.get(s) or {}).get("status")
                        old_st = (old.get(s) or {}).get("status", "OK")
                        if new_st and new_st != old_st and self.truth is not None:
                            typ = (data.get(s) or {}).get("type")
                            self.log(f"Tower: {d}, sensor {s} → {new_st}" + (f" ({typ})" if typ and new_st != "OK" else ""),
                                     "fdi-" + new_st.lower())
                    self.fdi[d] = data
            elif topic.endswith("/status"):
                d = tp.drone_id_from(topic)
                if d and isinstance(data, str):
                    self.status[d] = data

    def _track_victims(self) -> None:
        victims, _ = explain_victims(self.truth, self.plan, self.fdi)
        for v in victims:
            old = self._victim_status.get(v["id"])
            if old != v["status"] and v["status"] != "nevazuta":
                self.log(f"Victim #{v['id']}: {v['text']}", "victim-" + v["status"])
            self._victim_status[v["id"]] = v["status"]

    def snapshot(self) -> dict[str, Any]:
        with self.lock:
            victims, false_alarms = explain_victims(self.truth, self.plan, self.fdi)
            truth_drones = (self.truth or {}).get("drones", {})
            thr = self.cfg["swarm"]["victim_threshold_c"]
            drones = {}
            boards = {d for d in self.wokwi_base if d in self.status}
            for d in sorted(set(self.telemetry) | set(truth_drones) | boards):
                m = self.telemetry.get(d, {})
                tr = truth_drones.get(d, {})
                gps = m.get("gps") or {}
                t_max = (m.get("thermal") or {}).get("t_max")
                reported = [gps.get("x"), gps.get("y")] if gps.get("x") is not None else None
                drones[d] = {
                    "true": [tr["x"], tr["y"], tr["z"]] if tr else None,
                    "reported": reported,
                    "base": self.wokwi_base.get(d) if not tr and reported is None else None,
                    "seen": d in self.telemetry,
                    "mode": m.get("mode"), "t_max": t_max, "hot": t_max is not None and t_max >= thr,
                    "faults": tr.get("faults", []),
                    "fdi": {s: (self.fdi.get(d, {}).get(s) or {}).get("status", "OK") for s in SENSORS},
                    "online": self.status.get(d, "online") == "online",
                    "tel": m,
                    "lost": self._rx.get(d, {}).get("lost", 0),
                    "age_s": round(time.time() - self._rx[d]["wall"], 1) if d in self._rx else None,
                }
            return {
                "t": self.now(),
                "connected_sim": self.truth is not None,
                "plan": self.plan,
                "drones": drones,
                "victims": victims,
                "false_alarms": false_alarms,
                "events": list(self.events),
            }
