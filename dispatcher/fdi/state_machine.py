"""Per-sensor state machine (§5.4): OK → SUSPECT → FAULTY → RECOVERING → OK.

  OK          → SUSPECT     evidence of a fault (unique isolation for this sensor)
  SUSPECT     → FAULTY      the evidence persists for `persistence_steps` steps and confirmation is allowed
              → OK          the evidence disappears (transient alarm)
  FAULTY      → RECOVERING  the evidence disappears
  RECOVERING  → OK          no evidence for `hysteresis_steps` steps (hysteresis)
              → FAULTY      the evidence reappears (intermittent fault)
"""
from __future__ import annotations

from dataclasses import dataclass, field

OK, SUSPECT, FAULTY, RECOVERING = "OK", "SUSPECT", "FAULTY", "RECOVERING"


@dataclass
class SensorStateMachine:
    persistence: int
    hysteresis: int
    state: str = OK
    count: int = 0
    t_onset: float | None = None      # start of the current episode (first entry into SUSPECT)
    t_detect: float | None = None     # time of FAULTY confirmation
    fault_type: str | None = None
    confidence: float = 0.0
    history: list[tuple[float, str]] = field(default_factory=list)

    def _go(self, state: str, now: float) -> None:
        self.state, self.count = state, 0
        self.history.append((now, state))

    def update(self, evidence: bool, now: float, can_confirm: bool = True, immediate: bool = False) -> bool:
        """Returns True if the state changed."""
        prev = self.state
        if self.state == OK:
            if evidence:
                self.t_onset, self.t_detect, self.fault_type = now, None, None
                self._go(SUSPECT, now)
                self.count = 1
        elif self.state == SUSPECT:
            if not evidence:
                self.t_onset = None
                self._go(OK, now)
            else:
                self.count += 1
        elif self.state == FAULTY:
            if not evidence:
                self._go(RECOVERING, now)
                self.count = 1
        elif self.state == RECOVERING:
            if evidence:
                self._go(FAULTY, now)
            else:
                self.count += 1
                if self.count >= self.hysteresis:
                    self.t_onset = None
                    self._go(OK, now)
        if self.state == SUSPECT and evidence and (immediate or (self.count >= self.persistence and can_confirm)):
            self.t_detect = now
            self._go(FAULTY, now)
        return self.state != prev

    def force(self, state: str, now: float) -> bool:
        """Direct transition (e.g. link timeout: the missing messages are already persistent)."""
        if self.state == state:
            return False
        if state == FAULTY:
            if self.t_onset is None:
                self.t_onset = now
            if self.t_detect is None or self.state in (OK, SUSPECT):
                self.t_detect = now
        self._go(state, now)
        return True
