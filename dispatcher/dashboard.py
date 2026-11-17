"""Dashboard (§3.3): mission map and FDI state, from the dispatcher's MQTT messages.

Listens to <prefix>/swarm/plan, <prefix>/fdi/+/state and telemetry (reported positions).
Has no access to the simulated ground truth.

  python -m dispatcher.dashboard                          # live window (matplotlib)
  python -m dispatcher.dashboard --snapshot out.png --after 30
  python -m dispatcher.dashboard --from-run results/runs/06c_thermal_stuck/seed42/fdi --snapshot out.png
"""
from __future__ import annotations

import argparse
import json
import threading
import time
from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle

from common import messages
from common.config import load_config, mqtt_prefix, utf8_console
from common.topics import Topics

# colors: cells in a single hue (magnitude: uncovered → active → covered);
# FDI state with the status palette, always paired with a text label
CELL = {".": "#f1f0ec", "a": "#a9c8f0", "#": "#2a78d6"}
STATUS = {"OK": "#0ca30c", "SUSPECT": "#fab219", "RECOVERING": "#fab219", "FAULTY": "#d03b3b"}
SEVERITY = {"OK": 0, "RECOVERING": 1, "SUSPECT": 1, "FAULTY": 2}
INK, INK2, SURFACE = "#0b0b0b", "#52514e", "#fcfcfb"


class DashboardState:
    def __init__(self):
        self.plan: dict[str, Any] | None = None
        self.fdi: dict[str, dict[str, Any]] = {}
        self.pos: dict[str, tuple[float, float]] = {}
        self.lock = threading.Lock()

    def on_message(self, topics: Topics, topic: str, payload: bytes) -> None:
        try:
            data = messages.decode(payload)
        except ValueError:
            return
        with self.lock:
            if topic == topics.swarm_plan():
                self.plan = data
            elif topic.endswith("/state") and "/fdi/" in topic:
                drone = topics.drone_id_from(topic)   # from the topic: old retained messages may have a different format
                if drone:
                    self.fdi[drone] = data
            elif topic.endswith("/telemetry") and data.get("gps", {}).get("x") is not None:
                self.pos[data["drone_id"]] = (data["gps"]["x"], data["gps"]["y"])


def worst(state: dict[str, Any]) -> tuple[str, list[str]]:
    bad = [(s, v["status"]) for s, v in state.items() if isinstance(v, dict) and v.get("status", "OK") != "OK"]
    if not bad:
        return "OK", []
    status = max((st for _, st in bad), key=lambda st: SEVERITY[st])
    return status, [f"{s}:{st}" for s, st in bad]


def render(ax_map, ax_txt, st: DashboardState, cfg: dict[str, Any]) -> None:
    w, h = cfg["scenario"]["area_m"]
    nx, ny = cfg["scenario"]["grid_cells"]
    cw, ch = w / nx, h / ny
    ax_map.clear()
    ax_txt.clear()
    ax_txt.axis("off")
    with st.lock:
        plan, fdi, pos = st.plan, dict(st.fdi), dict(st.pos)
    if plan:
        for row_i, row in enumerate(plan["grid"]):          # row 0 = top (max y)
            j = ny - 1 - row_i
            for i, c in enumerate(row):
                ax_map.add_patch(Rectangle((i * cw + 1, j * ch + 1), cw - 2, ch - 2, color=CELL.get(c, CELL["."]), lw=0))
        for v in plan["victims"]:
            confirmed = v["status"] == "confirmed"
            ax_map.plot(v["x"], v["y"], marker="*", ms=14, color=INK if confirmed else "none", mec=INK, mew=1.2)
            ax_map.annotate("victim" if confirmed else v["status"], (v["x"], v["y"]), xytext=(6, 6),
                            textcoords="offset points", fontsize=7, color=INK2)
        for did, a in plan["agents"].items():
            if did not in pos and a.get("pos"):
                pos[did] = tuple(a["pos"])
    lines = []
    for did in sorted(pos):
        status, bad = worst(fdi.get(did, {}))
        x, y = pos[did]
        ax_map.plot(x, y, "o", ms=9, color=STATUS[status], mec=SURFACE, mew=2)
        ax_map.annotate(did, (x, y), xytext=(7, -3), textcoords="offset points", fontsize=8, color=INK)
        agent = (plan or {}).get("agents", {}).get(did, {})
        mode = agent.get("mode", "?")
        extra = f"  withdrawn: {agent['retired']}" if agent.get("retired") else ""
        lines.append((status, f"{did}  {mode:<8} {status:<10} {', '.join(bad)}{extra}"))
    ax_map.set_xlim(0, w)
    ax_map.set_ylim(0, h)
    ax_map.set_aspect("equal")
    ax_map.set_xticks([i * cw for i in range(nx + 1)])
    ax_map.set_yticks([j * ch for j in range(ny + 1)])
    ax_map.tick_params(labelsize=6, colors=INK2)
    ax_map.grid(False)
    cov = plan["coverage"] if plan else 0.0
    t = plan["t"] if plan else 0.0
    ax_map.set_title(f"SAR mission – t = {t:.0f} s, coverage {100 * cov:.0f}%", fontsize=11, color=INK)
    ax_txt.text(0.0, 1.0, "FDI state per drone", fontsize=10, fontweight="bold", color=INK, va="top")
    for k, (status, text) in enumerate(lines):
        y = 0.92 - 0.07 * k
        ax_txt.plot(0.02, y, "o", ms=8, color=STATUS[status], transform=ax_txt.transAxes)
        ax_txt.text(0.06, y, text, fontsize=8, family="monospace", color=INK, va="center", transform=ax_txt.transAxes)
    legend = [("uncovered cell", CELL["."]), ("cell in progress", CELL["a"]), ("covered cell", CELL["#"])]
    for k, (label, color) in enumerate(legend):
        y = 0.25 - 0.06 * k
        ax_txt.add_patch(Rectangle((0.0, y - 0.02), 0.04, 0.04, color=color, transform=ax_txt.transAxes))
        ax_txt.text(0.06, y, label, fontsize=8, color=INK2, va="center", transform=ax_txt.transAxes)


def load_run(st: DashboardState, run_dir: Path, at: float | None = None) -> None:
    """State of a run (plan.jsonl + fdi.jsonl) at time `at` (final by default) – offline rendering."""
    plans = [json.loads(line) for line in open(run_dir / "plan.jsonl", encoding="utf-8")]
    st.plan = [p for p in plans if at is None or p["t"] <= at][-1]
    for line in open(run_dir / "fdi.jsonl", encoding="utf-8"):
        r = json.loads(line)
        if at is None or r["now"] <= at:
            st.fdi.setdefault(r["drone_id"], {})[r["sensor"]] = {"status": r["status"]}


def main() -> None:
    ap = argparse.ArgumentParser(description="Dashboard FDI-SAR")
    ap.add_argument("--config", default=None)
    ap.add_argument("--snapshot", default=None, help="save a PNG and exit")
    ap.add_argument("--after", type=float, default=5.0, help="seconds of listening before the snapshot")
    ap.add_argument("--from-run", default=None, help="run directory (results/runs/...) instead of MQTT")
    ap.add_argument("--at", type=float, default=None, help="with --from-run: the simulated time to display")
    args = ap.parse_args()
    utf8_console()
    cfg = load_config(args.config)
    st = DashboardState()
    plt.rcParams.update({"figure.facecolor": SURFACE, "axes.facecolor": SURFACE, "savefig.facecolor": SURFACE})
    fig, (ax_map, ax_txt) = plt.subplots(1, 2, figsize=(11, 6), gridspec_kw={"width_ratios": [1.3, 1]})

    if args.from_run:
        load_run(st, Path(args.from_run), args.at)
        render(ax_map, ax_txt, st, cfg)
        fig.tight_layout()
        fig.savefig(args.snapshot or "dashboard.png", dpi=120)
        return

    import paho.mqtt.client as mqtt
    topics = Topics(mqtt_prefix(cfg))
    client = mqtt.Client(mqtt.CallbackAPIVersion.VERSION2, client_id=f"dashboard-{int(time.time())}")
    client.on_message = lambda c, u, m: st.on_message(topics, m.topic, m.payload)
    client.connect(cfg["mqtt"]["host"], cfg["mqtt"]["port"])
    client.subscribe([(topics.swarm_plan(), 0), (topics.fdi_state("+"), 0), (topics.telemetry("+"), 0)])
    client.loop_start()
    try:
        if args.snapshot:
            time.sleep(args.after)
            render(ax_map, ax_txt, st, cfg)
            fig.tight_layout()
            fig.savefig(args.snapshot, dpi=120)
        else:
            plt.ion()
            while plt.fignum_exists(fig.number):
                render(ax_map, ax_txt, st, cfg)
                fig.tight_layout()
                plt.pause(1.0)
    finally:
        client.loop_stop()


if __name__ == "__main__":
    main()
