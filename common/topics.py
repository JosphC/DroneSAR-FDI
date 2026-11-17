"""The MQTT contract (§7): the single source of topic names."""
from __future__ import annotations


class Topics:
    def __init__(self, prefix: str):
        self.prefix = prefix.rstrip("/")

    def telemetry(self, drone_id: str = "+") -> str:
        return f"{self.prefix}/drone/{drone_id}/telemetry"

    def status(self, drone_id: str = "+") -> str:
        return f"{self.prefix}/drone/{drone_id}/status"

    def cmd(self, drone_id: str = "+") -> str:
        return f"{self.prefix}/drone/{drone_id}/cmd"

    def bus(self, drone_id: str = "+") -> str:
        """Sensor bus statistics of the Wokwi node (UART/I2C/SPI), D-72."""
        return f"{self.prefix}/drone/{drone_id}/bus"

    def fdi_state(self, drone_id: str = "+") -> str:
        return f"{self.prefix}/fdi/{drone_id}/state"

    def swarm_plan(self) -> str:
        return f"{self.prefix}/swarm/plan"

    def sim_fault(self) -> str:
        return f"{self.prefix}/sim/fault"

    def sim_victim(self) -> str:
        """Operator → simulator: add / remove victims during the run (control panel)."""
        return f"{self.prefix}/sim/victim"

    def sim_truth(self) -> str:
        """Simulator → operator panel: the ground truth (victims, true positions, what the camera saw).
        The dispatcher does NOT subscribe here (§15)."""
        return f"{self.prefix}/sim/truth"

    def drone_id_from(self, topic: str) -> str | None:
        """Extracts <id> from <prefix>/drone/<id>/... or <prefix>/fdi/<id>/..."""
        if not topic.startswith(self.prefix + "/"):
            return None
        parts = topic[len(self.prefix) + 1:].split("/")
        if len(parts) == 3 and parts[0] in ("drone", "fdi"):
            return parts[1]
        return None
