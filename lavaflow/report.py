"""Build the structured, model-ready description of a simulation run."""

from __future__ import annotations

import math

import numpy as np

from .flow import FlowResult, summarize_sensitivity
from .terrain import TerrainFeatures


def _bearing_deg(frm: tuple[int, int], to: tuple[int, int]) -> float:
    dr, dc = to[0] - frm[0], to[1] - frm[1]
    return round(math.degrees(math.atan2(dc, -dr)) % 360.0, 1)


def _angular_gap(a: float, b: float) -> float:
    return abs(((a - b + 180.0) % 360.0) - 180.0)


def _local_relief(elevation: np.ndarray, cell: tuple[int, int], radius: int = 2) -> dict:
    r, c = cell
    win = elevation[max(0, r - radius): r + radius + 1, max(0, c - radius): c + radius + 1]
    return {
        "window_cells": f"{2 * radius + 1}x{2 * radius + 1}",
        "min_m": round(float(win.min()), 2),
        "max_m": round(float(win.max()), 2),
        "relief_m": round(float(win.max() - win.min()), 2),
    }


def describe_cell(elevation: np.ndarray, features: TerrainFeatures, cell: tuple[int, int]) -> dict:
    dist = math.hypot(cell[0] - features.summit[0], cell[1] - features.summit[1])
    bearing = _bearing_deg(features.summit, cell) if dist > 0 else None
    out = {
        "row_col": list(cell),
        "elevation_m": round(float(elevation[cell]), 2),
        "distance_from_summit_cells": round(dist, 2),
        "bearing_from_summit_deg": bearing,
        "inside_cone_footprint": dist <= features.cone_radius,
        "inside_summit_crater": dist <= features.crater_radius * 1.5,
        "distance_to_closed_basin_cells": round(
            math.hypot(cell[0] - features.closed_basin[0], cell[1] - features.closed_basin[1]), 2
        ),
        "distance_to_parasitic_cone_cells": round(
            math.hypot(cell[0] - features.parasitic_cone[0], cell[1] - features.parasitic_cone[1]), 2
        ),
        "local_relief": _local_relief(elevation, cell),
    }
    if bearing is not None:
        gaps = [(_angular_gap(bearing, b), b) for b in features.valley_bearings_deg]
        gap, b = min(gaps)
        out["nearest_radial_valley_bearing_deg"] = b
        out["angular_offset_from_that_valley_deg"] = round(gap, 1)
    return out


def _downsample(seq: list, max_points: int) -> list:
    if len(seq) <= max_points:
        return seq
    idx = np.linspace(0, len(seq) - 1, max_points).round().astype(int)
    return [seq[i] for i in sorted(set(idx.tolist()))]


def build_analysis_payload(
    elevation: np.ndarray,
    features: TerrainFeatures,
    primary: FlowResult,
    sensitivity: list[FlowResult] | None = None,
    terrain_kind: str = "synthetic",
) -> dict:
    """Build the JSON the LLM explains. ``terrain_kind`` is "synthetic" or "real" (e.g. a DEM)."""
    profile = list(zip([list(p) for p in primary.path], primary.path_elevations_m))
    return {
        "model_description": {
            "algorithm": "D8 steepest descent; slope = drop / step distance (1 or sqrt(2)); strictly downhill moves only",
            "stops_on": ["local_minimum", "grid_boundary", "loop_detected", "max_iterations"],
            "not_modelled": ["viscosity", "cooling/solidification", "effusion rate", "flow thickness and spreading",
                             "levee/channel formation", "topographic change from deposits", "real DEM data"],
        },
        "terrain_kind": terrain_kind,
        "terrain": features.to_dict(),
        "grid_elevation_range_m": [round(float(elevation.min()), 2), round(float(elevation.max()), 2)],
        "source_context": describe_cell(elevation, features, primary.source),
        "end_context": describe_cell(elevation, features, primary.end),
        "primary_path": {
            "source_row_col": list(primary.source),
            "source_elevation_m": primary.source_elevation_m,
            "end_row_col": list(primary.end),
            "end_elevation_m": primary.end_elevation_m,
            "elevation_change_m": primary.elevation_change_m,
            "steps": primary.steps,
            "path_length_grid_units": primary.path_length_grid_units,
            "straight_line_distance_grid_units": primary.straight_line_distance_grid_units,
            "mean_slope_m_per_grid_unit": primary.mean_slope_m_per_unit,
            "max_single_step_drop_m": primary.max_step_drop_m,
            "termination": primary.termination,
            "reached_local_minimum": primary.reached_local_minimum,
            "reached_grid_boundary": primary.reached_grid_boundary,
            "max_iterations": primary.max_iterations,
            "overall_bearing_source_to_end_deg": _bearing_deg(primary.source, primary.end)
            if primary.steps else None,
            "elevation_profile_row_col_m": _downsample(profile, 80),
        },
        "neighbour_sensitivity": summarize_sensitivity(primary, sensitivity or []),
    }
