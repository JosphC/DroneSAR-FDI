"""Sector reallocation (§6): the cells of a drone removed from the mission, or cells
put back into the queue, are distributed to available drones by cost = load + distance."""
from __future__ import annotations

import math

from dispatcher.swarm.planner import Cell, Grid


def queue_end(grid: Grid, queue: list[Cell], pos: tuple[float, float]) -> tuple[float, float]:
    return grid.center(queue[-1]) if queue else pos


def reassign(cells: list[Cell], queues: dict[str, list[Cell]], positions: dict[str, tuple[float, float]],
             grid: Grid, cell_time_s: float, speed_mps: float) -> dict[Cell, str]:
    """Distributes `cells` (in order) by appending them to `queues` (modified in place).

    A drone's cost for a cell: the work time already queued + the transfer
    time from the end of its queue to the cell. The lowest value wins
    ("closest / least loaded").
    """
    out: dict[Cell, str] = {}
    if not queues:
        return out
    for c in cells:
        cx, cy = grid.center(c)

        def cost(d: str) -> float:
            ex, ey = queue_end(grid, queues[d], positions[d])
            return len(queues[d]) * cell_time_s + math.hypot(cx - ex, cy - ey) / speed_mps

        best = min(sorted(queues), key=cost)
        queues[best].append(c)
        out[c] = best
    return out


def steal_for(newcomer: str, queues: dict[str, list[Cell]]) -> list[Cell]:
    """A newcomer (e.g. the Wokwi node connected later) takes over the final half
    of the longest queue."""
    donors = [d for d in queues if d != newcomer and queues[d]]
    if not donors:
        return []
    donor = max(sorted(donors), key=lambda d: len(queues[d]))
    k = len(queues[donor]) // 2
    taken = queues[donor][len(queues[donor]) - k:]
    del queues[donor][len(queues[donor]) - k:]
    return taken
