"""Simplified gravity-driven downhill flow paths (D8 steepest descent).

From the current cell the path moves to whichever of the 8 neighbours has the
steepest strictly-downhill slope, where slope = elevation drop / step distance
(1 for edge neighbours, sqrt(2) for diagonals). The path stops when:

* ``local_minimum``  - no neighbour is lower than the current cell (pit or flat);
* ``grid_boundary``  - the path reaches an edge cell and leaves the modelled domain;
* ``loop_detected``  - a cell would be revisited (defensive; impossible with strict descent);
* ``max_iterations`` - the explicit step cap was hit.

This is a deterministic geometric model only. It ignores viscosity, cooling,
effusion rate, flow thickness, and spreading.
"""

from __future__ import annotations

import math
from dataclasses import asdict, dataclass

import numpy as np

DEFAULT_MAX_ITERATIONS = 1000

# Fixed neighbour order makes tie-breaking deterministic: N, NE, E, SE, S, SW, W, NW.
NEIGHBOURS: tuple[tuple[int, int], ...] = (
    (-1, 0), (-1, 1), (0, 1), (1, 1), (1, 0), (1, -1), (0, -1), (-1, -1),
)

TERMINATION_REASONS = ("local_minimum", "grid_boundary", "loop_detected", "max_iterations")


@dataclass
class FlowResult:
    source: tuple[int, int]
    source_elevation_m: float
    end: tuple[int, int]
    end_elevation_m: float
    elevation_change_m: float
    path: list[tuple[int, int]]
    path_elevations_m: list[float]
    steps: int
    path_length_grid_units: float
    straight_line_distance_grid_units: float
    mean_slope_m_per_unit: float
    max_step_drop_m: float
    termination: str
    reached_local_minimum: bool
    reached_grid_boundary: bool
    max_iterations: int

    def to_dict(self) -> dict:
        d = asdict(self)
        d["source"] = list(self.source)
        d["end"] = list(self.end)
        d["path"] = [list(p) for p in self.path]
        return d


def is_boundary(cell: tuple[int, int], shape: tuple[int, int]) -> bool:
    r, c = cell
    return r == 0 or c == 0 or r == shape[0] - 1 or c == shape[1] - 1


def next_cell(elevation: np.ndarray, cell: tuple[int, int]) -> tuple[int, int] | None:
    """Return the steepest strictly-downhill neighbour, or ``None`` if there is none."""
    rows, cols = elevation.shape
    r, c = cell
    z0 = elevation[r, c]
    best: tuple[int, int] | None = None
    best_slope = 0.0
    for dr, dc in NEIGHBOURS:
        nr, nc = r + dr, c + dc
        if not (0 <= nr < rows and 0 <= nc < cols):
            continue
        dist = math.sqrt(2.0) if dr and dc else 1.0
        slope = (z0 - elevation[nr, nc]) / dist
        if slope > best_slope:
            best_slope = slope
            best = (nr, nc)
    return best


def trace_flow_path(
    elevation: np.ndarray,
    source: tuple[int, int],
    max_iterations: int = DEFAULT_MAX_ITERATIONS,
) -> FlowResult:
    """Trace a single downhill path from ``source`` (row, col)."""
    if elevation.ndim != 2:
        raise ValueError("elevation must be a 2-D array")
    if max_iterations < 1:
        raise ValueError("max_iterations must be >= 1")
    rows, cols = elevation.shape
    r, c = int(source[0]), int(source[1])
    if not (0 <= r < rows and 0 <= c < cols):
        raise ValueError(f"source {source} is outside the {rows}x{cols} grid")

    current = (r, c)
    path = [current]
    visited = {current}
    length = 0.0
    max_drop = 0.0
    termination = "max_iterations"

    for _ in range(max_iterations):
        if is_boundary(current, elevation.shape):
            termination = "grid_boundary"
            break
        nxt = next_cell(elevation, current)
        if nxt is None:
            termination = "local_minimum"
            break
        if nxt in visited:
            termination = "loop_detected"
            break
        drop = float(elevation[current] - elevation[nxt])
        max_drop = max(max_drop, drop)
        length += math.sqrt(2.0) if (nxt[0] != current[0] and nxt[1] != current[1]) else 1.0
        path.append(nxt)
        visited.add(nxt)
        current = nxt
    else:
        # Loop exhausted without a break: re-check whether the final cell is terminal anyway.
        if is_boundary(current, elevation.shape):
            termination = "grid_boundary"
        elif next_cell(elevation, current) is None:
            termination = "local_minimum"

    z_src = float(elevation[path[0]])
    z_end = float(elevation[current])
    total_drop = z_src - z_end
    return FlowResult(
        source=path[0],
        source_elevation_m=round(z_src, 2),
        end=current,
        end_elevation_m=round(z_end, 2),
        elevation_change_m=round(z_end - z_src, 2),
        path=path,
        path_elevations_m=[round(float(elevation[p]), 2) for p in path],
        steps=len(path) - 1,
        path_length_grid_units=round(length, 3),
        straight_line_distance_grid_units=round(math.hypot(current[0] - path[0][0], current[1] - path[0][1]), 3),
        mean_slope_m_per_unit=round(total_drop / length, 3) if length > 0 else 0.0,
        max_step_drop_m=round(max_drop, 2),
        termination=termination,
        reached_local_minimum=termination == "local_minimum",
        reached_grid_boundary=termination == "grid_boundary",
        max_iterations=max_iterations,
    )


def trace_sensitivity_paths(
    elevation: np.ndarray,
    source: tuple[int, int],
    max_iterations: int = DEFAULT_MAX_ITERATIONS,
) -> list[FlowResult]:
    """Trace paths from the 8 cells adjacent to ``source`` to show source-position sensitivity."""
    rows, cols = elevation.shape
    out = []
    for dr, dc in NEIGHBOURS:
        nr, nc = source[0] + dr, source[1] + dc
        if 0 <= nr < rows and 0 <= nc < cols:
            out.append(trace_flow_path(elevation, (nr, nc), max_iterations))
    return out


def summarize_sensitivity(primary: FlowResult, others: list[FlowResult]) -> dict:
    """Compact, numeric summary of how neighbouring sources behave relative to the primary path."""
    if not others:
        return {}
    primary_cells = set(primary.path)
    ends = {}
    for res in others:
        ends.setdefault(tuple(res.end), []).append(list(res.source))
    return {
        "neighbour_sources_traced": len(others),
        "distinct_end_cells": len(ends),
        "end_cells": [
            {"end_row_col": list(end), "count": len(srcs), "sources_row_col": srcs} for end, srcs in ends.items()
        ],
        "share_end_with_primary": sum(1 for r in others if r.end == primary.end),
        "terminations": {t: sum(1 for r in others if r.termination == t) for t in TERMINATION_REASONS
                         if any(r.termination == t for r in others)},
        "path_length_range_grid_units": [
            min(r.path_length_grid_units for r in others),
            max(r.path_length_grid_units for r in others),
        ],
        "elevation_change_range_m": [
            min(r.elevation_change_m for r in others),
            max(r.elevation_change_m for r in others),
        ],
        "mean_fraction_of_cells_shared_with_primary": round(
            float(np.mean([len(primary_cells & set(r.path)) / len(r.path) for r in others])), 3
        ),
    }
