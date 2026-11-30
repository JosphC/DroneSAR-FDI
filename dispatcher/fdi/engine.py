"""The FDI engine: residuals → detectors → isolation → state machine, per drone (§5).

Per-sensor output (§5.3):
  {drone_id, sensor, status ∈ {OK, SUSPECT, FAULTY, RECOVERING}, fault_type_est, confidence, t_detect}
The sensors are gps, baro, thermal, plus `link` for total loss of telemetry.
"""
from __future__ import annotations

import math
from collections import deque
from dataclasses import dataclass, field
from typing import Any

from dispatcher.fdi.detectors import DetectorBank, StuckDetector
from dispatcher.fdi.isolation import PRIMARY_STREAMS, SENSORS, classify, isolate, residual_alarms
from dispatcher.fdi.residuals import STREAMS, ResidualGenerator
from dispatcher.fdi.state_machine import FAULTY, OK, RECOVERING, SUSPECT, SensorStateMachine

LINK = "link"
ALL_SENSORS = SENSORS + (LINK,)

# raw channels checked for frozen values; the value used for classification
STUCK_CHANNELS = {"gps": ("x", "y"), "baro": ("alt_m",), "thermal": ("t_max", "t_mean")}
VALUE_CHANNEL = {"gps": "x", "baro": "alt_m", "thermal": "t_mean"}
# streams whose detectors are reset when the sensor returns to OK
SENSOR_STREAMS = {"gps": ("gps_model_x", "gps_model_y", "alt_baro_gps"),
                  "baro": ("baro_dyn", "swarm_baro", "alt_baro_gps"),
                  "thermal": ("thermal_local", "thermal_swarm")}
# streams whose σ is dominated by real spatial variation, not noise: gross errors only
THRESHOLD_ONLY = {"thermal_swarm": ("threshold",)}
# streams without which a sensor's health cannot be judged (thermal_swarm only catches gross errors)
OBSERVED_BY = {"thermal": ("thermal_local",)}
# stream → the sensor whose primary stream it is (first match, as in PRIMARY_STREAMS order)
STREAM_SENSOR: dict[str, str] = {}
for _sensor, _streams in PRIMARY_STREAMS.items():
    for _s in _streams:
        STREAM_SENSOR.setdefault(_s, _sensor)


@dataclass
class _DroneFdi:
    banks: dict[str, DetectorBank]
    stuck: dict[tuple[str, str], StuckDetector]
    sm: dict[str, SensorStateMachine]
    hist: dict[str, deque]
    nulls: dict[str, int] = field(default_factory=lambda: {s: 0 for s in SENSORS})
    low_gps: int = 0                                     # consecutive samples with the GPS residual back to normal
    last_now: float | None = None
    ep_cells: set = field(default_factory=set)          # §16.4: cells visited during the thermal episode
    ep_travel: float = 0.0
    ep_last_pos: tuple[float, float] | None = None


class FdiEngine:
    def __init__(self, cfg: dict[str, Any]):
        self.cfg = cfg
        f = cfg["fdi"]
        self.f = f
        self.gen = ResidualGenerator(cfg)
        self.timeout_s = f["timeout"]["missing_msgs"] / cfg["telemetry"]["rate_hz"]
        self.missing_msgs = f["timeout"]["missing_msgs"]
        self.phys_lo, self.phys_hi = f["thermal_phys_range_c"]
        sc = cfg["scenario"]
        self.cell_w = sc["area_m"][0] / sc["grid_cells"][0]
        self.cell_h = sc["area_m"][1] / sc["grid_cells"][1]
        self.hist_len = int(math.ceil((f["classify"]["lookback_s"] * 4) * cfg["telemetry"]["rate_hz"]))
        self.sensor_sigma = {
            ("gps", "x"): cfg["sensors"]["gps"]["sigma_m"], ("gps", "y"): cfg["sensors"]["gps"]["sigma_m"],
            ("baro", "alt_m"): cfg["sensors"]["baro"]["sigma_alt_m"],
            ("thermal", "t_max"): cfg["sensors"]["thermal"]["sigma_c"],
            ("thermal", "t_mean"): cfg["sensors"]["thermal"]["sigma_c"],
        }
        self.drones: dict[str, _DroneFdi] = {}

    # --- construction ---
    def _new_drone(self) -> _DroneFdi:
        f = self.f
        return _DroneFdi(
            banks={s: DetectorBank(self.cfg, THRESHOLD_ONLY.get(s)) for s in STREAMS},
            stuck={k: StuckDetector(f["stuck"]["window_n"], sig, f["stuck"]["var_ratio_min"])
                   for k, sig in self.sensor_sigma.items()},
            sm={s: SensorStateMachine(f["persistence_steps"], f["hysteresis_steps"]) for s in ALL_SENSORS},
            hist={s: deque(maxlen=self.hist_len) for s in STREAMS},
        )

    def _reset_detectors(self, d: _DroneFdi) -> None:
        fresh = self._new_drone()
        d.banks, d.stuck, d.hist = fresh.banks, fresh.stuck, fresh.hist
        d.nulls = {s: 0 for s in SENSORS}

    # --- queries ---
    def output(self, drone: str, sensor: str) -> dict[str, Any]:
        sm = self.drones[drone].sm[sensor]
        return {"drone_id": drone, "sensor": sensor, "status": sm.state,
                "fault_type_est": sm.fault_type if sm.state != OK else None,
                "confidence": sm.confidence if sm.state != OK else 0.0,
                "t_detect": sm.t_detect, "t_onset": sm.t_onset}

    def state(self, drone: str) -> dict[str, dict[str, Any]]:
        return {s: self.output(drone, s) for s in ALL_SENSORS} if drone in self.drones else {}

    def compact_state(self, drone: str, now: float) -> dict[str, Any]:
        """The form published on <prefix>/fdi/<id>/state: fits in the ESP32's 512 B buffer."""
        out: dict[str, Any] = {"drone_id": drone, "t": round(now, 1)}
        for s in ALL_SENSORS:
            o = self.output(drone, s)
            out[s] = {"status": o["status"], "type": o["fault_type_est"], "conf": o["confidence"],
                      "t_detect": None if o["t_detect"] is None else round(o["t_detect"], 1)}
        return out

    def status(self, drone: str, sensor: str) -> str:
        d = self.drones.get(drone)
        return d.sm[sensor].state if d else OK

    def position(self, drone: str) -> tuple[float, float] | None:
        return self.gen.position(drone)

    # --- processing ---
    def check_timeouts(self, now: float) -> list[dict[str, Any]]:
        changes = []
        for did, d in self.drones.items():
            sm = d.sm[LINK]
            if d.last_now is not None and now - d.last_now > self.timeout_s + 1e-9 and sm.state != FAULTY:
                sm.force(FAULTY, now)
                sm.fault_type, sm.confidence = "dropout", 1.0
                changes.append(self.output(did, LINK))
        return changes

    def link_lost(self, drone: str, now: float) -> list[dict[str, Any]]:
        """The drone announced `offline` (Last Will on a crash, or a clean stop): the link is lost now,
        without waiting for the telemetry timeout. It recovers as after a timeout, once telemetry resumes."""
        d = self.drones.get(drone)
        sm = d.sm[LINK] if d else None
        if sm is None or sm.state == FAULTY:
            return []
        sm.force(FAULTY, now)
        sm.fault_type, sm.confidence = "dropout", 1.0
        return [self.output(drone, LINK)]

    def process(self, msg: dict[str, Any], now: float) -> tuple[dict[str, Any], list[dict[str, Any]]]:
        did = msg["drone_id"]
        d = self.drones.get(did)
        if d is None:
            d = self.drones[did] = self._new_drone()
        changes: list[dict[str, Any]] = []

        gap = d.last_now is not None and now - d.last_now > self.timeout_s + 1e-9
        if gap:
            self._reset_detectors(d)
        if d.sm[LINK].state != OK or gap:
            if gap and d.sm[LINK].state != FAULTY:
                d.sm[LINK].force(FAULTY, now)
                d.sm[LINK].fault_type, d.sm[LINK].confidence = "dropout", 1.0
                changes.append(self.output(did, LINK))
            if d.sm[LINK].update(False, now):
                changes.append(self.output(did, LINK))
        d.last_now = now

        trust = {s: d.sm[s].state == OK for s in SENSORS}
        res = self.gen.update(msg, trust, now)

        stream_flags: dict[str, dict[str, bool]] = {}
        rec_r: dict[str, list[float]] = {}
        for s in STREAMS:
            v = res[s]
            z = None if v is None else v[0] / v[1]
            stream_flags[s] = d.banks[s].update(z)
            if v is not None:
                sensor = STREAM_SENSOR.get(s)
                val = msg[sensor][VALUE_CHANNEL[sensor]] if sensor else None
                d.hist[s].append((msg["t"], v[0], z, val))
                rec_r[s] = [round(v[0], 4), round(z, 3)]

        self._check_step_fault_end(d, did, res, stream_flags)
        raw = self._raw_evidence(d, msg)
        active = residual_alarms(stream_flags)
        evidence = isolate(active, raw)
        self._track_thermal_episode(d, did, res)

        for s in SENSORS:
            ev = evidence[s]
            sm = d.sm[s]
            if not ev.active and any(res[st] is None for st in OBSERVED_BY.get(s, ())):
                # No evidence, but also no way to see any: over ground that no trusted drone has mapped yet,
                # the thermal residual is unavailable. Absence of evidence is not evidence of absence, so the
                # state is held: otherwise a confirmed fault decays to OK (and the faulty camera is trusted
                # again), and a SUSPECT episode restarts later with a too-late onset.
                continue
            immediate = bool(set(ev.reasons) & {"stuck", "phys", "null"})
            can_confirm = s != "thermal" or (len(d.ep_cells) >= self.f["thermal_min_cells_for_fault"]
                                              and d.ep_travel >= self.f["thermal_min_travel_m"])
            changed = sm.update(ev.active, now, can_confirm, immediate)
            direct = bool(set(ev.reasons) & {"stuck", "null"})
            settled = sm.t_onset is not None and now - sm.t_onset > self.f["classify"]["lookback_s"]
            if sm.state in (FAULTY, SUSPECT) and ev.active and (not settled or direct or sm.fault_type is None):
                ftype = self._classify(d, s, ev, stream_flags)
                # a new type estimate, while FAULTY, is reported as a change
                changed |= sm.state == FAULTY and sm.fault_type is not None and ftype != sm.fault_type
                sm.fault_type, sm.confidence = ftype, ev.confidence
            if changed and sm.state == OK and sm.history[-2:-1] and sm.history[-2][1] == RECOVERING:
                self.gen.reanchor(did, s)
                for st in SENSOR_STREAMS[s]:
                    d.banks[st] = DetectorBank(self.cfg, THRESHOLD_ONLY.get(st))
            if changed:
                changes.append(self.output(did, s))
                if s == "thermal" and sm.state == FAULTY:
                    # The drone's recent contributions leave the map: a drift contaminates them from before
                    # the detected onset, and the real start time is unknown, so the margin is two
                    # classification windows. Older ones stay: purging everything left a lone drone (the
                    # Wokwi node) with an empty map, so once repaired its sensor could never be seen healthy.
                    since = float("-inf") if sm.t_onset is None else sm.t_onset - 2 * self.f["classify"]["lookback_s"]
                    self.gen.map.purge(did, since)

        record = {"t": msg["t"], "now": now, "drone_id": did, "r": rec_r,
                  "flags": {s: "".join(k[0].upper() for k, a in fl.items() if a)
                            for s, fl in stream_flags.items() if any(fl.values())},
                  "state": {s: d.sm[s].state for s in ALL_SENSORS if d.sm[s].state != OK}}
        return record, changes

    def _check_step_fault_end(self, d: _DroneFdi, did: str, res: dict[str, Any],
                              stream_flags: dict[str, dict[str, bool]]) -> None:
        """End of a step-like GPS fault (bias/jump): the residual drops sharply below
        reanchor_z·σ and stays there for `reanchor_samples` samples. On dead-reckoning,
        the reference has meanwhile accumulated errors (turns) that would keep the alarm active; we
        re-anchor it to GPS and reset the detectors. A drift has no such drop and stays FAULTY."""
        sm = d.sm["gps"]
        vals = [res[s] for s in ("gps_model_x", "gps_model_y")]
        if sm.state not in (FAULTY, RECOVERING) or sm.fault_type not in ("bias", "jump") or None in vals:
            d.low_gps = 0
            return
        low = all(abs(r / sig) < self.f["reanchor_z"] for r, sig in vals)
        d.low_gps = d.low_gps + 1 if low else 0
        if d.low_gps >= self.f["reanchor_samples"]:
            d.low_gps = 0
            self.gen.reanchor(did, "gps")
            for st in SENSOR_STREAMS["gps"]:
                d.banks[st] = DetectorBank(self.cfg, THRESHOLD_ONLY.get(st))
                stream_flags[st] = {k: False for k in stream_flags[st]}

    def _raw_evidence(self, d: _DroneFdi, msg: dict[str, Any]) -> dict[str, set[str]]:
        raw: dict[str, set[str]] = {s: set() for s in SENSORS}
        for s, chans in STUCK_CHANNELS.items():
            stuck = [d.stuck[(s, c)].update(msg[s][c]) for c in chans]
            if all(stuck):
                raw[s].add("stuck")
            if any(msg[s][c] is None for c in chans):
                d.nulls[s] += 1
            else:
                d.nulls[s] = 0
            if d.nulls[s] >= self.missing_msgs:
                raw[s].add("null")
        th = msg["thermal"]
        if any(v is not None and not (self.phys_lo <= v <= self.phys_hi) for v in (th["t_max"], th["t_mean"])):
            raw["thermal"].add("phys")
        return raw

    def _track_thermal_episode(self, d: _DroneFdi, did: str, res: dict[str, Any]) -> None:
        """§16.4: cells and distance are counted only while the instantaneous deviation actually exists
        (|z| ≥ thermal_persist_z), not while CUSUM still "remembers" a hotspot."""
        pos = self.gen.position(did)
        v = res["thermal_local"] or res["thermal_swarm"]
        elevated = v is not None and abs(v[0] / v[1]) >= self.f["thermal_persist_z"]
        if d.sm["thermal"].state == OK or pos is None:
            d.ep_cells, d.ep_travel, d.ep_last_pos = set(), 0.0, pos
            if pos is not None and elevated:
                d.ep_cells.add((int(pos[0] // self.cell_w), int(pos[1] // self.cell_h)))
            return
        if elevated:
            d.ep_cells.add((int(pos[0] // self.cell_w), int(pos[1] // self.cell_h)))
            if d.ep_last_pos is not None:
                d.ep_travel += math.hypot(pos[0] - d.ep_last_pos[0], pos[1] - d.ep_last_pos[1])
        d.ep_last_pos = pos

    def _classify(self, d: _DroneFdi, sensor: str, ev, stream_flags) -> str:
        sm = d.sm[sensor]
        t0 = (sm.t_onset if sm.t_onset is not None else 0.0) - self.f["classify"]["lookback_s"]
        best, best_score = [], -1.0
        # Threshold-only streams (thermal_swarm: vs the swarm median, whose level follows the background of
        # each area) are a fallback: their spatial structure would read as a ramp and bias the type.
        streams = PRIMARY_STREAMS[sensor]
        if any(x[0] >= t0 for s in streams if s not in THRESHOLD_ONLY for x in d.hist[s]):
            streams = tuple(s for s in streams if s not in THRESHOLD_ONLY)
        for s in streams:
            h = [x for x in d.hist[s] if x[0] >= t0]
            if h:
                score = sum(abs(x[2]) for x in h) / len(h)
                if score > best_score:
                    best, best_score = h, score
        return classify(sensor, ev.reasons, best, sm.t_onset if sm.t_onset is not None else 0.0, self.cfg)
