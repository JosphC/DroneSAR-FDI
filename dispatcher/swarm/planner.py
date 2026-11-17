"""Planning (§6): grid sectors, in-cell coverage paths, initial allocation.

The dispatcher knows only the mission geometry (area, grid) and the thermal sensor's
FOV radius, not the victims' positions.
"""
from __future__ import annotations

import math
from typing import Any

Cell = tuple[int, int]


class Grid:
    def __init__(self, cfg: dict[str, Any]):
        sc = cfg["scenario"]
        self.width, self.height = (float(v) for v in sc["area_m"])
        self.nx, self.ny = (int(v) for v in sc["grid_cells"])
        self.cell_w, self.cell_h = self.width / self.nx, self.height / self.ny

    def cells(self) -> list[Cell]:
        return [(i, j) for i in range(self.nx) for j in range(self.ny)]

    def center(self, c: Cell) -> tuple[float, float]:
        return (c[0] + 0.5) * self.cell_w, (c[1] + 0.5) * self.cell_h

    def cell_of(self, x: float, y: float) -> Cell:
        return (min(max(int(x // self.cell_w), 0), self.nx - 1),
                min(max(int(y // self.cell_h), 0), self.ny - 1))

    def serpentine(self) -> list[Cell]:
        """"Lawnmower" order of the cells: column by column, alternating direction."""
        order = []
        for i in range(self.nx):
            js = range(self.ny) if i % 2 == 0 else range(self.ny - 1, -1, -1)
            order += [(i, j) for j in js]
        return order


def cell_path(grid: Grid, cell: Cell, fov_radius: float, z: float,
              start_near: tuple[float, float] | None = None) -> list[dict[str, float]]:
    """Passes parallel to the y axis through the cell, spaced ≤ 2·fov apart (full coverage).
    Of the 4 variants (x direction × y direction), the one starting closest is chosen."""
    x0, y0 = cell[0] * grid.cell_w, cell[1] * grid.cell_h
    n_pass = max(1, math.ceil(grid.cell_w / (2.0 * fov_radius)))
    xs = [x0 + grid.cell_w * (k + 0.5) / n_pass for k in range(n_pass)]
    best = None
    for x_order in (xs, xs[::-1]):
        for up in (True, False):
            wps, going_up = [], up
            for x in x_order:
                ya, yb = (y0, y0 + grid.cell_h) if going_up else (y0 + grid.cell_h, y0)
                wps += [{"x": round(x, 2), "y": round(ya, 2), "z": z}, {"x": round(x, 2), "y": round(yb, 2), "z": z}]
                going_up = not going_up
            d = 0.0 if start_near is None else math.hypot(wps[0]["x"] - start_near[0], wps[0]["y"] - start_near[1])
            if best is None or d < best[0]:
                best = (d, wps)
    return best[1]


def path_length(wps: list[dict[str, float]]) -> float:
    return sum(math.hypot(b["x"] - a["x"], b["y"] - a["y"]) for a, b in zip(wps, wps[1:]))


def lawnmower_allocation(grid: Grid, drone_ids: list[str]) -> dict[str, list[Cell]]:
    """The serpentine order of the grid split into contiguous bands, one per drone."""
    order = grid.serpentine()
    n = len(drone_ids)
    out, start = {}, 0
    for k, d in enumerate(drone_ids):
        end = round((k + 1) * len(order) / n)
        out[d] = order[start:end]
        start = end
    return out
