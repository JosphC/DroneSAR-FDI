"""Running the experiments (§11), in-process and fast-forward (§16.5).

Each scenario × seed × mode (fdi / baseline) combination produces a directory
  <out>/runs/<scenario>/seed<S>/<mode>/
    events.jsonl, fdi.jsonl, plan.jsonl   – the dispatcher's outputs (it sees only telemetry)
    residuals.jsonl                       – only for the first seed, fdi mode (plots)
    truth.jsonl                           – the simulated GROUND TRUTH, 1 Hz: used only for evaluation
    meta.json                             – the scenario, faults, real victims, duration

Examples:
  python -m experiments.run_experiment                          # all scenarios, default seeds
  python -m experiments.run_experiment experiments/scenarios/02_gps_bias.yaml --seeds 42
  python -m experiments.run_experiment --jobs 8 --out results
"""
from __future__ import annotations

import argparse
import json
import logging
import os
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
from typing import Any

import yaml

from common.clock import SimClock
from common.config import load_config, utf8_console
from dispatcher.logger import RunLogger
from dispatcher.main import Dispatcher
from drone_sim.swarm_sim import SimOutbox, SwarmSim

ROOT = Path(__file__).resolve().parent
DEFAULT_SEEDS = (42, 7, 3, 11, 23)
TRUTH_PERIOD_S = 1.0


def load_scenario(path: str | Path) -> dict[str, Any]:
    with open(path, encoding="utf-8") as f:
        sc = yaml.safe_load(f)
    sc["id"] = Path(path).stem
    sc.setdefault("faults", [])
    return sc


def _thermal_ok(drone, t: float) -> bool:
    """Ground truth: the thermal sensor actually works (has no active fault)."""
    return not any(f.sensor in ("thermal", "all") for f in drone.faults.active(t))


def run_one(scenario_path: str, seed: int, fdi: bool, out_root: str, residuals: bool,
            config_path: str | None = None) -> dict[str, Any]:
    logging.disable(logging.INFO)
    sc = load_scenario(scenario_path)
    cfg = load_config(config_path)
    cfg["seed"] = seed
    cfg["fdi"]["enabled"] = fdi
    n = sc.get("n_drones", cfg["swarm"]["n_drones"])
    mode = "fdi" if fdi else "baseline"
    base = Path(out_root) / "runs" / sc["id"] / f"seed{seed}"

    t_wall = time.perf_counter()
    sim = SwarmSim(cfg, n, SimClock(cfg["sim"]["dt_s"], fast=True))
    sim.schedule_faults(sc["faults"])
    streams = {"events", "fdi", "plan"} | ({"residuals"} if residuals else set())
    truth_steps = round(TRUTH_PERIOD_S / sim.clock.dt)
    with RunLogger(cfg, run_id=mode, base_dir=base, streams=streams) as lg, \
            open(base / mode / "truth.jsonl", "w", encoding="utf-8") as truth:
        disp = Dispatcher(cfg, lg, outbox=SimOutbox(sim))
        sim.sinks.append(disp.handle_telemetry)
        while sim.clock.t < sc["duration_s"] - 1e-9:
            sim.step()
            if sim.clock.step % truth_steps == 0:
                t = sim.clock.t
                for d in sim.drones.values():
                    tr = d.truth
                    truth.write(json.dumps({"t": t, "drone_id": d.drone_id, "x": round(tr.x, 2), "y": round(tr.y, 2),
                                            "z": round(tr.z, 2), "thermal_ok": _thermal_ok(d, t), "mode": d.mode}) + "\n")
        final_plan = disp.coordinator.plan(sim.clock.t) if disp.coordinator else None
    meta = {
        "scenario": sc["id"], "name": sc.get("name", sc["id"]), "description": sc.get("description", ""),
        "seed": seed, "mode": mode, "duration_s": sc["duration_s"], "n_drones": n,
        "faults": sc["faults"], "victims": [{"x": v.x, "y": v.y, "temp_c": v.temp_c} for v in sim.scenario.victims],
        "area_m": cfg["scenario"]["area_m"], "grid_cells": cfg["scenario"]["grid_cells"],
        "fov_radius_m": cfg["scenario"]["thermal_fov_radius_m"], "final_plan": final_plan,
        "wall_s": round(time.perf_counter() - t_wall, 2),
    }
    (base / mode / "meta.json").write_text(json.dumps(meta, ensure_ascii=False, indent=1), encoding="utf-8")
    return {"scenario": sc["id"], "seed": seed, "mode": mode, "wall_s": meta["wall_s"],
            "coverage": final_plan["coverage"] if final_plan else None}


def main() -> None:
    ap = argparse.ArgumentParser(description="FDI-SAR experiments (fast-forward)")
    ap.add_argument("scenarios", nargs="*", help="YAML files (default: all in experiments/scenarios)")
    ap.add_argument("--seeds", type=int, nargs="+", default=list(DEFAULT_SEEDS))
    ap.add_argument("--modes", nargs="+", choices=["fdi", "baseline"], default=["fdi", "baseline"])
    ap.add_argument("--jobs", type=int, default=max(1, (os.cpu_count() or 2) - 1))
    ap.add_argument("--out", default="results")
    ap.add_argument("--config", default=None)
    args = ap.parse_args()
    utf8_console()

    paths = args.scenarios or sorted(str(p) for p in (ROOT / "scenarios").glob("*.yaml"))
    jobs = []
    for p in paths:
        sc = load_scenario(p)
        if sc.get("manual"):
            print(f"[skipped] {sc['id']}: manual scenario (see the description)")
            continue
        for k, seed in enumerate(args.seeds):
            for mode in args.modes:
                jobs.append((p, seed, mode == "fdi", args.out, k == 0 and mode == "fdi", args.config))
    t0 = time.perf_counter()
    print(f"{len(jobs)} runs, {args.jobs} processes")
    with ProcessPoolExecutor(max_workers=args.jobs) as ex:
        futs = [ex.submit(run_one, *j) for j in jobs]
        for f in as_completed(futs):
            r = f.result()
            print(f"  {r['scenario']:28s} seed={r['seed']:<3d} {r['mode']:8s} coverage={r['coverage']:.2f} ({r['wall_s']:.1f} s)")
    print(f"done in {time.perf_counter() - t0:.0f} s → {args.out}/runs; next: python -m experiments.evaluate --out {args.out}")


if __name__ == "__main__":
    main()
