"""Experiment evaluation (§12): FDI metrics, mission impact, tables and plots.

Reads <out>/runs/** (produced by run_experiment.py). The ground truth (truth.jsonl, meta.json) is
used ONLY here, during evaluation (§15).

Outputs in <out>/:
  faults.csv          – one row per injected fault (detection, delay, isolation, type)
  runs.csv            – one row per run (false alarms, coverage, victims)
  summary_fdi.csv     – FDI metrics aggregated per scenario
  summary_mission.csv – mission impact, FDI vs baseline
  tables.md           – the tables above, in Markdown
  plots/*.png         – residuals, confusion matrices, coverage curves, delays

Run:  python -m experiments.evaluate --out results
"""
from __future__ import annotations

import argparse
import csv
import json
import math
from collections import defaultdict
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

from common.config import load_config, utf8_console  # noqa: E402

# --- palette (dataviz: categorical slots 1–2, neutral strokes for text) ---
C_FDI, C_BASE = "#2a78d6", "#eb6834"
INK, INK2, MUTED, GRID, SURFACE = "#0b0b0b", "#52514e", "#8a8984", "#e4e3df", "#fcfcfb"
SENSOR_OF = {"all": "link"}
SENSORS = ("gps", "baro", "thermal", "link")
TYPES = ("bias", "drift", "stuck", "noise", "dropout", "spike", "scale", "jump")
RASTER_M = 5.0
VICTIM_MATCH_M = 15.0
COVERAGE_TARGET = 0.95


def _style() -> None:
    plt.rcParams.update({
        "figure.facecolor": SURFACE, "axes.facecolor": SURFACE, "savefig.facecolor": SURFACE,
        "axes.edgecolor": GRID, "axes.labelcolor": INK2, "axes.titlecolor": INK, "axes.titlesize": 11,
        "axes.titleweight": "bold", "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.8,
        "xtick.color": INK2, "ytick.color": INK2, "text.color": INK, "font.size": 9,
        "axes.spines.top": False, "axes.spines.right": False, "legend.frameon": False,
        "lines.linewidth": 2.0,
    })


def _jsonl(path: Path) -> list[dict[str, Any]]:
    if not path.exists():
        return []
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


# ------------------------------------------------------------------ FDI
def fault_groups(meta: dict[str, Any], grace_s: float) -> dict[tuple[str, str], dict[str, Any]]:
    """Injected faults, grouped by (drone, FDI sensor); intermittent windows are merged."""
    groups: dict[tuple[str, str], dict[str, Any]] = {}
    for f in meta["faults"]:
        key = (f["drone_id"], SENSOR_OF.get(f["sensor"], f["sensor"]))
        start = float(f.get("t_start", 0.0))
        end = start + float(f["duration"]) if f.get("duration") else float(meta["duration_s"])
        g = groups.setdefault(key, {"type": f["type"], "start": start, "end": end})
        g["start"], g["end"] = min(g["start"], start), max(g["end"], end)
    for g in groups.values():
        g["end_grace"] = g["end"] + grace_s
    return groups


def episodes(fdi: list[dict[str, Any]], status: str) -> list[dict[str, Any]]:
    """Episode starts: entry into `status` from a non-fault state (OK/SUSPECT)."""
    prev: dict[tuple[str, str], str] = {}
    out = []
    for r in fdi:
        key = (r["drone_id"], r["sensor"])
        before = prev.get(key, "OK")
        if r["status"] == status and before in (("OK", "SUSPECT") if status == "FAULTY" else ("OK",)):
            out.append(r)
        prev[key] = r["status"]
    return out


def eval_fdi(meta: dict[str, Any], fdi: list[dict[str, Any]], grace_s: float):
    groups = fault_groups(meta, grace_s)
    faulty = episodes(fdi, "FAULTY")
    rows, matched = [], set()
    for (drone, sensor), g in groups.items():
        hits = [e for e in faulty if e["drone_id"] == drone and e["sensor"] == sensor
                and g["start"] <= e["now"] <= g["end_grace"]]
        det = hits[0] if hits else None
        matched.update(id(e) for e in hits)
        wrong = [e for e in faulty if e["drone_id"] == drone and e["sensor"] != sensor
                 and (drone, e["sensor"]) not in groups and g["start"] <= e["now"] <= g["end_grace"]]
        last = [r for r in fdi if r["drone_id"] == drone and r["sensor"] == sensor
                and r["status"] in ("FAULTY", "RECOVERING") and r["now"] <= g["end_grace"]]
        est = last[-1]["fault_type_est"] if last else None
        rows.append({
            "drone_id": drone, "sensor": sensor, "type": g["type"], "t_start": g["start"],
            "detected": det is not None, "t_detect": det["t_detect"] if det else None,
            "delay_s": round(det["t_detect"] - g["start"], 2) if det else None,
            "isolation_ok": det is not None and not wrong, "isolated_as": det["sensor"] if det else
            (wrong[0]["sensor"] if wrong else "none"),
            "type_est": est, "type_ok": est == g["type"],
        })
    # false alarms: FAULTY episodes not matching any injected fault
    fa = [e for e in faulty if id(e) not in matched and not any(
        e["drone_id"] == d and e["sensor"] == s and g["start"] <= e["now"] <= g["end_grace"]
        for (d, s), g in groups.items())]
    suspects = [e for e in episodes(fdi, "SUSPECT") if not any(
        e["drone_id"] == d and g["start"] <= e["now"] <= g["end_grace"] for (d, _), g in groups.items())]
    return rows, fa, suspects


# ------------------------------------------------------------------ mission
def true_coverage(meta: dict[str, Any], truth: list[dict[str, Any]]) -> tuple[np.ndarray, np.ndarray]:
    """Real effective coverage over time: a 5 m raster seen by a thermal sensor that was actually
    working (ground truth), with the drone airborne."""
    w, h = meta["area_m"]
    nx, ny = int(math.ceil(w / RASTER_M)), int(math.ceil(h / RASTER_M))
    seen = np.zeros((nx, ny), dtype=bool)
    r = meta["fov_radius_m"] / RASTER_M
    k = int(math.ceil(r))
    offs = [(i, j) for i in range(-k, k + 1) for j in range(-k, k + 1) if i * i + j * j <= r * r]
    times, cov = [], []
    by_t: dict[float, list] = defaultdict(list)
    for rec in truth:
        by_t[rec["t"]].append(rec)
    for t in sorted(by_t):
        for rec in by_t[t]:
            if not rec["thermal_ok"] or rec["z"] < 1.0:
                continue
            ci, cj = int(rec["x"] // RASTER_M), int(rec["y"] // RASTER_M)
            for di, dj in offs:
                i, j = ci + di, cj + dj
                if 0 <= i < nx and 0 <= j < ny:
                    seen[i, j] = True
        times.append(t)
        cov.append(seen.mean())
    return np.array(times), np.array(cov)


def eval_victims(meta: dict[str, Any]) -> dict[str, Any]:
    conf = [v for v in (meta["final_plan"] or {}).get("victims", []) if v["status"] == "confirmed"]
    found, times, used = 0, [], set()
    for v in meta["victims"]:
        best = None
        for k, c in enumerate(conf):
            d = math.dist((v["x"], v["y"]), (c["x"], c["y"]))
            if k not in used and d <= VICTIM_MATCH_M and (best is None or d < best[0]):
                best = (d, k)
        if best:
            used.add(best[1])
            found += 1
            times.append(conf[best[1]]["t_confirm"])
    return {"victims": len(meta["victims"]), "found": found, "false_victims": len(conf) - len(used),
            "t_find_mean": round(float(np.mean(times)), 1) if times else None}


# ------------------------------------------------------------------ plots
def plot_residuals(run_dir: Path, meta: dict[str, Any], fdi_rows: list[dict[str, Any]], out: Path, z_max: float) -> None:
    res = _jsonl(run_dir / "residuals.jsonl")
    if not res or not meta["faults"]:
        return
    f0 = meta["faults"][0]
    drone, sensor = f0["drone_id"], SENSOR_OF.get(f0["sensor"], f0["sensor"])
    streams = {"gps": ["gps_model_x", "gps_model_y"], "baro": ["baro_dyn", "swarm_baro", "alt_baro_gps"],
               "thermal": ["thermal_local", "thermal_swarm"], "link": ["gps_model_x"]}[sensor]
    colors = ["#2a78d6", "#1baf7a", "#6250d6"]
    fig, ax = plt.subplots(figsize=(8, 3.6))
    t_start = float(f0.get("t_start", 0.0))
    lo, hi = max(0.0, t_start - 120), t_start + 240
    for s, c in zip(streams, colors):
        pts = [(r["t"], r["r"][s][1]) for r in res if r["drone_id"] == drone and s in r["r"] and lo <= r["t"] <= hi]
        if pts:
            t, z = zip(*pts)
            ax.plot(t, np.clip(z, -25, 25), color=c, lw=1.2, label=s)
    ax.axhspan(-z_max, z_max, color=GRID, alpha=0.5, lw=0)
    ax.axvline(t_start, color=INK2, ls="--", lw=1.2)
    ax.annotate("fault injected", (t_start, ax.get_ylim()[1]), xytext=(4, -12), textcoords="offset points",
                color=INK2, fontsize=8)
    det = next((r for r in fdi_rows if r["drone_id"] == drone and r["sensor"] == sensor and r["detected"]), None)
    if det:
        ax.axvline(det["t_detect"], color=INK, lw=1.2)
        ax.annotate(f"FAULTY ({det['type_est']}, +{det['delay_s']:.1f} s)", (det["t_detect"], ax.get_ylim()[0]),
                    xytext=(4, 6), textcoords="offset points", color=INK, fontsize=8)
    ax.set_title(f"{meta['name']} – normalized residuals z = r/σ, {drone}")
    ax.set_xlabel("simulated time [s]")
    ax.set_ylabel(f"z (gray band: |z| ≤ {z_max:g})")
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.2), ncols=len(streams))
    fig.tight_layout()
    fig.savefig(out, dpi=130)
    plt.close(fig)


def plot_confusion(matrix: np.ndarray, rows: list[str], cols: list[str], title: str, out: Path,
                   xlabel: str, ylabel: str) -> None:
    fig, ax = plt.subplots(figsize=(1.0 + 0.75 * len(cols), 0.9 + 0.5 * len(rows)))
    ax.grid(False)
    vmax = max(1, matrix.max())
    ax.imshow(matrix, cmap="Blues", vmin=0, vmax=vmax, aspect="auto")
    for i in range(len(rows)):
        for j in range(len(cols)):
            if matrix[i, j]:
                ax.text(j, i, int(matrix[i, j]), ha="center", va="center",
                        color="white" if matrix[i, j] > 0.55 * vmax else INK, fontsize=9)
    ax.set_xticks(range(len(cols)), cols, rotation=30, ha="right")
    ax.set_yticks(range(len(rows)), rows)
    ax.set_xlabel(xlabel)
    ax.set_ylabel(ylabel)
    ax.set_title(title)
    fig.tight_layout()
    fig.savefig(out, dpi=130)
    plt.close(fig)


def plot_coverage(curves: dict[str, list[tuple[np.ndarray, np.ndarray]]], title: str, out: Path) -> None:
    fig, ax = plt.subplots(figsize=(6.4, 3.4))
    for mode, color, label in (("fdi", C_FDI, "with FDI"), ("baseline", C_BASE, "without FDI (baseline)")):
        runs = curves.get(mode, [])
        if not runs:
            continue
        grid_t = runs[0][0]
        stack = np.array([np.interp(grid_t, t, c) for t, c in runs])
        for row in stack:
            ax.plot(grid_t, 100 * row, color=color, lw=0.8, alpha=0.25)
        mean = 100 * stack.mean(axis=0)
        ax.plot(grid_t, mean, color=color, lw=2.0, label=label)
        ax.annotate(f"{mean[-1]:.0f}%", (grid_t[-1], mean[-1]), xytext=(4, 0), textcoords="offset points",
                    color=INK2, va="center", fontsize=8)
    ax.axhline(100 * COVERAGE_TARGET, color=MUTED, ls=":", lw=1)
    ax.set_ylim(0, 105)
    ax.set_xlabel("simulated time [s]")
    ax.set_ylabel("real effective coverage [%]")
    ax.set_title(title)
    ax.legend(loc="lower right")
    fig.tight_layout()
    fig.savefig(out, dpi=130)
    plt.close(fig)


def plot_delays(summary: list[dict[str, Any]], out: Path) -> None:
    rows = [s for s in summary if s["delay_mean_s"] is not None]
    if not rows:
        return
    fig, ax = plt.subplots(figsize=(7, 0.45 * len(rows) + 1.2))
    names = [s["name"] for s in rows]
    vals = [s["delay_mean_s"] for s in rows]
    ax.barh(names, vals, color=C_FDI, height=0.6)
    for i, s in enumerate(rows):
        ax.annotate(f"{s['delay_mean_s']:.1f} s", (vals[i], i), xytext=(4, 0), textcoords="offset points",
                    va="center", color=INK2, fontsize=8)
    ax.invert_yaxis()
    ax.grid(axis="y", visible=False)
    ax.set_xlabel("mean detection delay, t_detect − t_start [s]")
    ax.set_title("Detection time per scenario")
    fig.tight_layout()
    fig.savefig(out, dpi=130)
    plt.close(fig)


# ------------------------------------------------------------------ main
def _write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    if not rows:
        return
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def _md_table(rows: list[dict[str, Any]], cols: list[tuple[str, str]]) -> str:
    def fmt(v):
        if v is None:
            return "–"
        if isinstance(v, float):
            return f"{v:.2f}" if abs(v) < 100 else f"{v:.0f}"
        return str(v)
    head = "| " + " | ".join(h for _, h in cols) + " |\n|" + "---|" * len(cols) + "\n"
    return head + "".join("| " + " | ".join(fmt(r[k]) for k, _ in cols) + " |\n" for r in rows)


def main() -> None:
    ap = argparse.ArgumentParser(description="FDI-SAR experiment evaluation")
    ap.add_argument("--out", default="results")
    ap.add_argument("--config", default=None)
    args = ap.parse_args()
    utf8_console()
    _style()
    cfg = load_config(args.config)
    f = cfg["fdi"]
    rate = cfg["telemetry"]["rate_hz"]
    grace_s = (f["persistence_steps"] + f["hysteresis_steps"]) / rate + f["classify"]["lookback_s"]
    out = Path(args.out)
    plots = out / "plots"
    plots.mkdir(parents=True, exist_ok=True)

    fault_rows, run_rows = [], []
    curves: dict[str, dict[str, list]] = defaultdict(lambda: defaultdict(list))
    names: dict[str, str] = {}
    sens_conf = np.zeros((len(SENSORS) + 1, len(SENSORS) + 1), dtype=int)   # + "none" row/column
    type_conf = np.zeros((len(TYPES), len(TYPES) + 1), dtype=int)
    for meta_path in sorted((out / "runs").glob("*/seed*/*/meta.json")):
        run_dir = meta_path.parent
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
        names[meta["scenario"]] = meta["name"]
        fdi = _jsonl(run_dir / "fdi.jsonl")
        t, cov = true_coverage(meta, _jsonl(run_dir / "truth.jsonl"))
        curves[meta["scenario"]][meta["mode"]].append((t, cov))
        reached = t[cov >= COVERAGE_TARGET]
        row = {"scenario": meta["scenario"], "seed": meta["seed"], "mode": meta["mode"],
               "duration_s": meta["duration_s"], "coverage_true": round(float(cov[-1]), 4),
               "coverage_dispatcher": (meta["final_plan"] or {}).get("coverage"),
               "t95_s": float(reached[0]) if len(reached) else None, **eval_victims(meta),
               "false_alarms": None, "suspect_episodes": None}
        if meta["mode"] == "fdi":
            rows, fa, sus = eval_fdi(meta, fdi, grace_s)
            for r in rows:
                fault_rows.append({"scenario": meta["scenario"], "seed": meta["seed"], **r})
                i = SENSORS.index(r["sensor"])
                sens_conf[i, SENSORS.index(r["isolated_as"]) if r["isolated_as"] in SENSORS else len(SENSORS)] += 1
                if r["detected"]:
                    est = r["type_est"] if r["type_est"] in TYPES else None
                    type_conf[TYPES.index(r["type"]), TYPES.index(est) if est else len(TYPES)] += 1
            for e in fa:
                sens_conf[len(SENSORS), SENSORS.index(e["sensor"])] += 1
            row["false_alarms"], row["suspect_episodes"] = len(fa), len(sus)
            # residuals are logged only for the first seed (run_experiment.py) ⇒ one plot per scenario
            plot_residuals(run_dir, meta, rows, plots / f"residuals_{meta['scenario']}.png", f["threshold"]["z_max"])
        run_rows.append(row)

    # --- FDI aggregation per scenario ---
    summary_fdi = []
    for sc in sorted(names):
        fr = [r for r in fault_rows if r["scenario"] == sc]
        rr = [r for r in run_rows if r["scenario"] == sc and r["mode"] == "fdi"]
        hours = sum(r["duration_s"] for r in rr) / 3600.0
        delays = [r["delay_s"] for r in fr if r["delay_s"] is not None]
        det = [r for r in fr if r["detected"]]
        summary_fdi.append({
            "scenario": sc, "name": names[sc], "runs": len(rr), "faults": len(fr),
            "detection_rate": round(len(det) / len(fr), 3) if fr else None,
            "delay_mean_s": round(float(np.mean(delays)), 2) if delays else None,
            "delay_max_s": round(float(np.max(delays)), 2) if delays else None,
            "isolation_acc": round(sum(r["isolation_ok"] for r in fr) / len(fr), 3) if fr else None,
            "type_acc": round(sum(r["type_ok"] for r in det) / len(det), 3) if det else None,
            "false_alarms": sum(r["false_alarms"] for r in rr),
            "false_alarms_per_h": round(sum(r["false_alarms"] for r in rr) / hours, 3) if hours else None,
            "suspect_per_h": round(sum(r["suspect_episodes"] for r in rr) / hours, 2) if hours else None,
        })
    # --- mission impact: FDI vs baseline ---
    summary_mission = []
    for sc in sorted(names):
        for mode in ("fdi", "baseline"):
            rr = [r for r in run_rows if r["scenario"] == sc and r["mode"] == mode]
            if not rr:
                continue
            t95 = [r["t95_s"] for r in rr if r["t95_s"] is not None]
            tf = [r["t_find_mean"] for r in rr if r["t_find_mean"] is not None]
            summary_mission.append({
                "scenario": sc, "name": names[sc], "mode": mode, "runs": len(rr),
                "coverage_true": round(float(np.mean([r["coverage_true"] for r in rr])), 3),
                "t95_s": round(float(np.mean(t95)), 0) if len(t95) == len(rr) else None,
                "t95_reached": f"{len(t95)}/{len(rr)}",
                "victims_found": f"{sum(r['found'] for r in rr)}/{sum(r['victims'] for r in rr)}",
                "false_victims": sum(r["false_victims"] for r in rr),
                "t_find_mean_s": round(float(np.mean(tf)), 0) if tf else None,
            })

    _write_csv(out / "faults.csv", fault_rows)
    _write_csv(out / "runs.csv", run_rows)
    _write_csv(out / "summary_fdi.csv", summary_fdi)
    _write_csv(out / "summary_mission.csv", summary_mission)

    plot_confusion(sens_conf, list(SENSORS) + ["(no fault)"], list(SENSORS) + ["undetected"],
                   "Isolation: injected vs. declared FAULTY", plots / "confusion_sensor.png",
                   "sensor declared FAULTY by FDI", "sensor with injected fault")
    plot_confusion(type_conf, list(TYPES), list(TYPES) + ["?"], "Classification: injected type vs. estimated type",
                   plots / "confusion_type.png", "estimated type", "injected type")
    plot_delays(summary_fdi, plots / "detection_delay.png")
    for sc, by_mode in curves.items():
        plot_coverage(by_mode, f"{names[sc]} – real coverage over time", plots / f"coverage_{sc}.png")

    md = ["## FDI metrics per scenario\n",
          _md_table(summary_fdi, [("name", "Scenario"), ("runs", "Runs"), ("faults", "Faults"),
                                  ("detection_rate", "Detection rate"), ("delay_mean_s", "Mean delay [s]"),
                                  ("delay_max_s", "Max delay [s]"), ("isolation_acc", "Isolation accuracy"),
                                  ("type_acc", "Type accuracy"), ("false_alarms", "False alarms"),
                                  ("false_alarms_per_h", "False alarms / h"), ("suspect_per_h", "SUSPECT / h")]),
          "\n## Mission impact: FDI vs. baseline\n",
          _md_table(summary_mission, [("name", "Scenario"), ("mode", "Mode"), ("coverage_true", "Real coverage"),
                                      ("t95_reached", "95% reached"), ("t95_s", "t₉₅ [s]"),
                                      ("victims_found", "Victims found"), ("false_victims", "False victims"),
                                      ("t_find_mean_s", "Mean time to find [s]")]),
          "\n## Individual faults\n",
          _md_table(fault_rows, [("scenario", "Scenario"), ("seed", "Seed"), ("drone_id", "Drone"),
                                 ("sensor", "Sensor"), ("type", "Type"), ("detected", "Detected"),
                                 ("delay_s", "Delay [s]"), ("isolated_as", "Isolated as"),
                                 ("type_est", "Estimated type")])]
    (out / "tables.md").write_text("".join(md), encoding="utf-8")
    print(f"{len(run_rows)} runs evaluated, {len(fault_rows)} faults → {out}/tables.md, {plots}/")


if __name__ == "__main__":
    main()
