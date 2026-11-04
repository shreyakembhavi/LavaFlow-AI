"""Deterministic synthetic volcanic terrain.

The grid is indexed as ``elevation[row, col]``. Row 0 is the northern edge and
column 0 is the western edge. Elevations are synthetic metres; one cell is one
grid unit. Nothing here represents a real volcano.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

DEFAULT_SIZE = 100


@dataclass(frozen=True)
class TerrainFeatures:
    """Known construction parameters, used to ground the AI interpretation."""

    size: int
    summit: tuple[int, int]
    cone_radius: float
    cone_height_m: float
    crater_radius: float
    crater_depth_m: float
    crater_breach_bearing_deg: float
    base_elevation_m: float
    regional_tilt: str
    valley_bearings_deg: tuple[float, ...]
    parasitic_cone: tuple[int, int]
    closed_basin: tuple[int, int]
    notes: list[str] = field(default_factory=list)

    def to_dict(self) -> dict:
        return {
            "grid_size": [self.size, self.size],
            "index_convention": "row increases southward, col increases eastward",
            "summit_cell_row_col": list(self.summit),
            "cone_radius_cells": self.cone_radius,
            "cone_height_m": self.cone_height_m,
            "summit_crater_radius_cells": self.crater_radius,
            "summit_crater_depth_m": self.crater_depth_m,
            "crater_breach_bearing_deg_clockwise_from_north": self.crater_breach_bearing_deg,
            "base_elevation_m": self.base_elevation_m,
            "regional_tilt": self.regional_tilt,
            "radial_valley_bearings_deg_clockwise_from_north": list(self.valley_bearings_deg),
            "parasitic_cone_row_col": list(self.parasitic_cone),
            "closed_basin_center_row_col": list(self.closed_basin),
            "notes": self.notes,
        }


def generate_terrain(size: int = DEFAULT_SIZE) -> tuple[np.ndarray, TerrainFeatures]:
    """Return a deterministic ``(size, size)`` elevation grid and its features.

    The same ``size`` always produces exactly the same grid: no random state is used.
    """
    if size < 20:
        raise ValueError("size must be at least 20 cells")

    s = size / DEFAULT_SIZE
    rows, cols = np.mgrid[0:size, 0:size].astype(float)

    summit = (int(round(48 * s)), int(round(50 * s)))
    dr = rows - summit[0]
    dc = cols - summit[1]
    r = np.hypot(dr, dc)
    # Bearing clockwise from north (row decreasing is north).
    bearing = np.degrees(np.arctan2(dc, -dr)) % 360.0

    base = 300.0
    cone_radius = 42.0 * s
    cone_height = 1800.0

    # Regional tilt: plain drops toward the south-east by ~240 m across the grid.
    tilt = -120.0 * (rows / (size - 1)) - 120.0 * (cols / (size - 1))
    z = base + tilt

    # Concave-up stratovolcano profile.
    def cone_profile(radius):
        return cone_height * np.clip(1.0 - radius / cone_radius, 0.0, None) ** 1.6

    # Summit crater: bowl below the rim, breached toward the south-south-east.
    crater_radius = 5.0 * s
    crater_depth = 140.0
    rim = cone_profile(crater_radius)
    bowl = rim - crater_depth * (1.0 - (r / crater_radius) ** 2)
    z += np.where(r < crater_radius, bowl, cone_profile(r))

    breach_bearing = 165.0
    ang_b = np.radians(((bearing - breach_bearing + 180.0) % 360.0) - 180.0)
    lateral_b = np.where(np.cos(ang_b) > 0, np.abs(np.sin(ang_b)) * r, np.inf)
    floor = base + tilt[summit] + rim - crater_depth
    notch = floor - 25.0 * (r / s)
    in_notch = (lateral_b < 1.5 * s) & (r < crater_radius + 14 * s)
    z = np.where(in_notch, np.minimum(z, notch), z)

    # Radial erosion valleys: deepest mid-flank, fading near summit and base.
    valley_bearings = (20.0, 95.0, 165.0, 230.0, 300.0)
    flank_weight = np.clip((r - 5 * s) / (10 * s), 0, 1) * np.clip((cone_radius - r) / (16 * s), 0, 1) ** 2
    for i, b in enumerate(valley_bearings):
        ang = np.radians(((bearing - b + 180.0) % 360.0) - 180.0)
        lateral = np.where(np.cos(ang) > 0, np.abs(np.sin(ang)) * r, np.inf)
        depth = 70.0 + 15.0 * i
        width = 2.6 * s
        z -= depth * flank_weight * np.exp(-((lateral / width) ** 2))

    # Parasitic cone on the north-east flank.
    parasitic = (int(round(28 * s)), int(round(74 * s)))
    rp = np.hypot(rows - parasitic[0], cols - parasitic[1])
    z += 260.0 * np.clip(1.0 - rp / (9 * s), 0, None) ** 1.4

    # Closed basin (lake-like depression) on the south-west plain.
    basin = (int(round(80 * s)), int(round(22 * s)))
    rb = np.hypot(rows - basin[0], cols - basin[1])
    z -= 90.0 * np.exp(-((rb / (7 * s)) ** 2))

    # Deterministic low-amplitude texture so the surface is not perfectly smooth.
    texture = 1.5 * np.sin(rows / (3.1 * s)) * np.cos(cols / (2.7 * s)) + 1.0 * np.sin((rows + cols) / (4.3 * s))
    z += texture

    features = TerrainFeatures(
        size=size,
        summit=summit,
        cone_radius=round(cone_radius, 2),
        cone_height_m=cone_height,
        crater_radius=round(crater_radius, 2),
        crater_depth_m=crater_depth,
        crater_breach_bearing_deg=breach_bearing,
        base_elevation_m=base,
        regional_tilt="plain descends ~240 m toward the south-east corner",
        valley_bearings_deg=valley_bearings,
        parasitic_cone=parasitic,
        closed_basin=basin,
        notes=[
            "Synthetic terrain built from analytic functions; not a real volcano.",
            "Low-amplitude sinusoidal texture (about +/-2.5 m) adds small local undulations.",
            "The summit cell lies on the crater floor; the highest cells are on the crater rim.",
        ],
    )
    return z.astype(np.float64), features
