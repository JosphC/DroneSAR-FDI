"""Starting and stopping the simulation from the panel: the dispatcher and the swarm as child processes.

Their output (stdout + stderr) is read line by line and kept for the "Logs" tab.
"""
from __future__ import annotations

import os
import socket
import subprocess
import sys
import threading
import time
from collections import deque
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parent.parent
BROKER_CONTAINER = "sar-mosquitto"          # container_name in docker-compose.yml
SCENARIOS = ROOT / "experiments" / "scenarios"
SPEEDS = (1, 2, 5, 10)


def list_scenarios() -> list[dict[str, str]]:
    import yaml
    out = []
    for p in sorted(SCENARIOS.glob("*.yaml")):
        if p.stem.startswith("11_"):          # the Wokwi scenario is manual
            continue
        try:
            name = (yaml.safe_load(p.read_text(encoding="utf-8")) or {}).get("name", p.stem)
        except (OSError, ValueError):
            name = p.stem
        out.append({"id": p.stem, "name": name})
    return out


def broker_up(host: str, port: int, timeout: float = 0.3) -> bool:
    try:
        with socket.create_connection((host, port), timeout=timeout):
            return True
    except OSError:
        return False


class ProcessLog:
    def __init__(self, maxlen: int = 4000):
        self.lock = threading.Lock()
        self.lines: deque[dict[str, Any]] = deque(maxlen=maxlen)
        self.seq = 0

    def add(self, src: str, text: str) -> None:
        level = "error" if any(w in text for w in ("ERROR", "Traceback", "Error:", "error")) else \
                "warning" if "WARNING" in text else "info"
        with self.lock:
            self.seq += 1
            self.lines.append({"seq": self.seq, "wall": time.time(), "src": src, "level": level, "text": text})

    def since(self, seq: int, limit: int = 1500) -> dict[str, Any]:
        with self.lock:
            return {"lines": [ln for ln in self.lines if ln["seq"] > seq][-limit:], "last": self.seq}


class SimRunner:
    def __init__(self, cfg: dict[str, Any], log: ProcessLog):
        self.cfg = cfg
        self.log = log
        self.lock = threading.Lock()
        self.procs: dict[str, subprocess.Popen] = {}
        self.params: dict[str, Any] | None = None
        self.started_wall: float | None = None
        self._busy = False

    # --- processes ---
    def _spawn(self, name: str, args: list[str]) -> subprocess.Popen:
        env = {**os.environ, "PYTHONUNBUFFERED": "1", "PYTHONIOENCODING": "utf-8"}
        flags = subprocess.CREATE_NEW_PROCESS_GROUP if os.name == "nt" else 0
        p = subprocess.Popen([sys.executable, "-u", "-m", *args], cwd=ROOT, env=env, stdout=subprocess.PIPE,
                             stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL, creationflags=flags,
                             encoding="utf-8", errors="replace", bufsize=1)
        self.log.add("panel", f"started {name}: python -m {' '.join(args)} (pid {p.pid})")

        def pump() -> None:
            for line in p.stdout:
                self.log.add(name, line.rstrip())
            self.log.add("panel", f"{name} stopped (code {p.wait()})")

        threading.Thread(target=pump, daemon=True).start()
        return p

    def running(self) -> bool:
        return any(p.poll() is None for p in self.procs.values())

    def start(self, n: int, speed: float, fdi: bool, scenario: str | None, config_path: str | None = None) -> None:
        n = max(0, min(int(n), 8))
        speed = float(speed)
        if speed not in SPEEDS:
            raise ValueError(f"speed must be one of {SPEEDS}")
        sc_path = None
        if scenario:
            sc_path = SCENARIOS / f"{scenario}.yaml"
            if not sc_path.is_file() or sc_path.parent != SCENARIOS:
                raise ValueError(f"unknown scenario: {scenario}")
        with self.lock:
            if self._busy:
                raise ValueError("the simulation is currently starting or stopping")
            self._busy = True
        try:
            self._stop_procs()
            conf = ["--config", config_path] if config_path else []
            disp = ["dispatcher.main", "--time-scale", f"{speed:g}"] + ([] if fdi else ["--no-fdi"]) + conf
            self.procs["dispatcher"] = self._spawn("dispatcher", disp)
            time.sleep(1.5)                      # the dispatcher listens before the drones appear
            if n > 0:                            # n = 0: only the Wokwi node
                swarm = ["drone_sim.swarm_sim", "--n", str(n), "--time-scale", f"{speed:g}"] + conf
                if sc_path:
                    swarm += ["--scenario", str(sc_path.relative_to(ROOT))]
                self.procs["drones"] = self._spawn("drones", swarm)
            self.params = {"n": n, "speed": speed, "fdi": fdi, "scenario": scenario}
            self.started_wall = time.time()
        finally:
            with self.lock:
                self._busy = False

    def _stop_procs(self) -> None:
        for name in ("drones", "dispatcher"):     # drones first, then the dispatcher
            p = self.procs.pop(name, None)
            if p is None or p.poll() is not None:
                continue
            p.terminate()
            try:
                p.wait(timeout=5)
            except subprocess.TimeoutExpired:
                p.kill()
            self.log.add("panel", f"stopped {name}")

    def stop(self) -> None:
        with self.lock:
            if self._busy:
                raise ValueError("the simulation is currently starting or stopping")
            self._busy = True
        try:
            self._stop_procs()
        finally:
            with self.lock:
                self._busy = False

    def status(self) -> dict[str, Any]:
        return {"running": self.running(), "busy": self._busy, "params": self.params,
                "procs": {k: {"pid": p.pid, "alive": p.poll() is None, "code": p.poll()} for k, p in self.procs.items()},
                "uptime_s": None if not self.running() or self.started_wall is None else round(time.time() - self.started_wall)}

    # --- broker ---
    def start_broker(self) -> None:
        def docker(*args: str) -> subprocess.CompletedProcess:
            r = subprocess.run(["docker", *args], cwd=ROOT, capture_output=True, text=True,
                               encoding="utf-8", errors="replace", timeout=120)
            for line in (r.stdout + r.stderr).splitlines():
                self.log.add("docker", line)
            return r

        def run() -> None:
            try:
                # A container with this name may already exist, created by another compose project (e.g. an
                # older copy of the repository): `compose up` would then fail with a name conflict.
                self.log.add("panel", f"starting the broker: docker start {BROKER_CONTAINER}")
                if docker("start", BROKER_CONTAINER).returncode == 0:
                    return
                self.log.add("panel", "no existing container, creating it: docker compose up -d")
                if docker("compose", "up", "-d").returncode != 0:
                    self.log.add("docker", "ERROR: the broker did not start. Is Docker Desktop open?")
            except (OSError, subprocess.TimeoutExpired) as e:
                self.log.add("docker", f"ERROR: {e}")
        threading.Thread(target=run, daemon=True).start()
