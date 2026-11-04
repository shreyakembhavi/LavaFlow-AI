import math

import numpy as np
import pytest

from lavaflow.flow import (
    NEIGHBOURS,
    next_cell,
    summarize_sensitivity,
    trace_flow_path,
    trace_sensitivity_paths,
)
from lavaflow.report import build_analysis_payload
from lavaflow.terrain import generate_terrain


def ramp(n=10):
    """Elevation decreasing eastward: each column is 1 m lower."""
    return np.tile(np.arange(n, 0, -1, dtype=float), (n, 1))


def bowl(n=11):
    rr, cc = np.mgrid[0:n, 0:n]
    c = n // 2
    return np.hypot(rr - c, cc - c).astype(float)


def test_ramp_flows_straight_east_to_boundary():
    z = ramp()
    res = trace_flow_path(z, (5, 2))
    assert res.termination == "grid_boundary"
    assert res.reached_grid_boundary and not res.reached_local_minimum
    assert res.path == [(5, c) for c in range(2, 10)]
    assert res.end == (5, 9)
    assert res.path_length_grid_units == pytest.approx(7.0)
    assert res.elevation_change_m == pytest.approx(-7.0)


def test_bowl_terminates_at_local_minimum_in_centre():
    z = bowl()
    res = trace_flow_path(z, (1, 1))
    assert res.termination == "local_minimum"
    assert res.end == (5, 5)
    assert res.path[-1] == (5, 5)
    assert res.path_length_grid_units == pytest.approx(4 * math.sqrt(2), abs=1e-3)


def test_every_step_is_strictly_downhill_and_to_a_neighbour():
    z, _ = generate_terrain()
    for src in [(48, 50), (40, 50), (60, 40), (48, 70), (20, 74), (10, 10), (75, 80)]:
        res = trace_flow_path(z, src)
        for a, b in zip(res.path, res.path[1:]):
            assert (b[0] - a[0], b[1] - a[1]) in NEIGHBOURS
            assert z[b] < z[a]
        assert len(set(res.path)) == len(res.path), "path revisited a cell"
        assert res.steps == len(res.path) - 1


def test_steepest_descent_prefers_distance_weighted_slope():
    z = np.full((3, 3), 10.0)
    z[0, 1] = 9.0   # straight N: drop 1, slope 1.0
    z[2, 2] = 8.7   # diagonal SE: drop 1.3, slope 0.919
    assert next_cell(z, (1, 1)) == (0, 1)
    z[2, 2] = 8.5   # diagonal SE: drop 1.5, slope 1.06
    assert next_cell(z, (1, 1)) == (2, 2)


def test_ties_are_broken_deterministically():
    z = np.full((3, 3), 5.0)
    z[1, 1] = 10.0
    z[1, 2] = 4.0  # E
    z[2, 1] = 4.0  # S
    assert next_cell(z, (1, 1)) == (1, 2)  # E precedes S in neighbour order


def test_flat_grid_stops_immediately():
    z = np.zeros((5, 5))
    res = trace_flow_path(z, (2, 2))
    assert res.termination == "local_minimum"
    assert res.steps == 0
    assert res.path_length_grid_units == 0.0
    assert res.mean_slope_m_per_unit == 0.0


def test_source_on_boundary_terminates_immediately():
    res = trace_flow_path(ramp(), (0, 3))
    assert res.termination == "grid_boundary"
    assert res.steps == 0


def test_max_iterations_caps_path():
    z = ramp(50)
    res = trace_flow_path(z, (25, 1), max_iterations=5)
    assert res.termination == "max_iterations"
    assert res.steps == 5
    assert not res.reached_grid_boundary and not res.reached_local_minimum


def test_max_iterations_exactly_reaching_boundary_reports_boundary():
    res = trace_flow_path(ramp(10), (5, 2), max_iterations=7)
    assert res.termination == "grid_boundary"


def test_every_cell_of_terrain_terminates_within_cap():
    z, _ = generate_terrain()
    cap = z.size
    for r in range(0, z.shape[0], 3):
        for c in range(0, z.shape[1], 3):
            res = trace_flow_path(z, (r, c), max_iterations=cap)
            assert res.termination in ("local_minimum", "grid_boundary")
            assert res.steps < cap


def test_invalid_inputs_raise():
    z = ramp()
    with pytest.raises(ValueError):
        trace_flow_path(z, (10, 0))
    with pytest.raises(ValueError):
        trace_flow_path(z, (-1, 0))
    with pytest.raises(ValueError):
        trace_flow_path(z, (1, 1), max_iterations=0)


def test_terrain_is_deterministic_and_volcanic():
    z1, f = generate_terrain()
    z2, _ = generate_terrain()
    assert z1.shape == (100, 100)
    np.testing.assert_array_equal(z1, z2)
    rim_max = z1.max()
    r, c = np.unravel_index(z1.argmax(), z1.shape)
    assert math.hypot(r - f.summit[0], c - f.summit[1]) <= f.crater_radius + 1
    assert z1[f.summit] < rim_max  # crater floor below rim
    assert z1[f.summit] > z1[0, 0] and z1[f.summit] > z1[-1, -1]


def test_designed_outcomes_on_synthetic_terrain():
    z, f = generate_terrain()
    assert trace_flow_path(z, (48, 50)).termination == "grid_boundary"  # crater drains via breach
    basin = trace_flow_path(z, (60, 40))
    assert basin.termination == "local_minimum"
    assert math.hypot(basin.end[0] - f.closed_basin[0], basin.end[1] - f.closed_basin[1]) <= 2


def test_sensitivity_and_payload_structure():
    z, f = generate_terrain()
    primary = trace_flow_path(z, (48, 50))
    others = trace_sensitivity_paths(z, (48, 50))
    assert len(others) == 8
    summary = summarize_sensitivity(primary, others)
    assert summary["neighbour_sources_traced"] == 8
    assert sum(e["count"] for e in summary["end_cells"]) == 8
    payload = build_analysis_payload(z, f, primary, others)
    p = payload["primary_path"]
    assert p["source_elevation_m"] == primary.source_elevation_m
    assert p["termination"] == "grid_boundary"
    assert payload["source_context"]["row_col"] == [48, 50]
