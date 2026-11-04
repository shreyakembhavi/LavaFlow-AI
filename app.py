"""LavaFlow AI - Terrain Intelligence (Streamlit app)."""

from __future__ import annotations

import json
import math

import numpy as np
import plotly.graph_objects as go
import streamlit as st
from dotenv import load_dotenv

from lavaflow import meta_client
from lavaflow.flow import DEFAULT_MAX_ITERATIONS, trace_flow_path, trace_sensitivity_paths
from lavaflow.report import build_analysis_payload
from lavaflow.terrain import generate_terrain

load_dotenv()

st.set_page_config(page_title="LavaFlow AI - Terrain Intelligence", page_icon="🌋", layout="wide")

st.markdown(
    """
    <style>
      .block-container {padding-top: 1.6rem; max-width: 1400px;}
      .lf-title {font-size: 2.1rem; font-weight: 700; letter-spacing: .02em; margin-bottom: 0;}
      .lf-title span {color: #ff6b2c;}
      .lf-sub {color: #9aa4b2; margin-top: .15rem; font-size: .98rem;}
      .lf-panel-label {text-transform: uppercase; letter-spacing: .12em; font-size: .75rem;
                       color: #ff8a50; font-weight: 600; margin-bottom: .2rem;}
      .lf-badge {display: inline-block; padding: .15rem .55rem; border-radius: 999px; font-size: .78rem;
                 font-weight: 600; border: 1px solid;}
      .lf-ok {color: #6ee7b7; border-color: #065f46; background: #022c22;}
      .lf-off {color: #fca5a5; border-color: #7f1d1d; background: #2a0b0b;}
      div[data-testid="stMetricValue"] {font-size: 1.35rem;}
    </style>
    """,
    unsafe_allow_html=True,
)

PRESETS = {
    "Summit crater (breached to SSE)": (48, 50),
    "North flank": (40, 50),
    "South-west flank (toward closed basin)": (60, 40),
    "East flank": (48, 70),
    "Parasitic cone, north-east": (28, 74),
    "North-west plain": (10, 10),
}
CUSTOM = "Custom coordinates"

TERMINATION_LABELS = {
    "local_minimum": "Local minimum (no lower neighbour)",
    "grid_boundary": "Grid boundary (left modelled domain)",
    "loop_detected": "Loop protection triggered",
    "max_iterations": "Maximum iterations reached",
}

LAVA = "#ff5a1f"
SENS = "rgba(255, 196, 120, 0.55)"
TERRAIN_SCALE = [
    [0.0, "#0b1d2a"], [0.15, "#1f3b3a"], [0.35, "#4a5a3a"], [0.55, "#7a6a4a"],
    [0.75, "#9c8b78"], [0.9, "#c9c2b8"], [1.0, "#f2efe9"],
]


@st.cache_data
def load_terrain():
    z, features = generate_terrain()
    return z, features


elevation, features = load_terrain()
N_ROWS, N_COLS = elevation.shape

if "src_row" not in st.session_state:
    st.session_state.src_row, st.session_state.src_col = PRESETS["Summit crater (breached to SSE)"]
    st.session_state.preset = "Summit crater (breached to SSE)"


def apply_preset():
    name = st.session_state.preset
    if name in PRESETS:
        st.session_state.src_row, st.session_state.src_col = PRESETS[name]


def mark_custom():
    current = (st.session_state.src_row, st.session_state.src_col)
    st.session_state.preset = next((k for k, v in PRESETS.items() if v == current), CUSTOM)


def run_simulation(src, max_iter, with_sensitivity):
    primary = trace_flow_path(elevation, src, max_iter)
    sensitivity = trace_sensitivity_paths(elevation, src, max_iter) if with_sensitivity else []
    payload = build_analysis_payload(elevation, features, primary, sensitivity)
    st.session_state.run = {"primary": primary, "sensitivity": sensitivity, "payload": payload}
    st.session_state.pop("analysis", None)


def terrain_figure(primary=None, sensitivity=(), pending=None):
    fig = go.Figure()
    fig.add_trace(go.Heatmap(
        z=elevation, colorscale=TERRAIN_SCALE, colorbar=dict(title="Elevation (m)", thickness=12),
        hovertemplate="row %{y}, col %{x}<br>%{z:.1f} m<extra></extra>",
    ))
    fig.add_trace(go.Contour(
        z=elevation, showscale=False, hoverinfo="skip",
        contours=dict(coloring="none", start=0, end=1800, size=100),
        line=dict(color="rgba(255,255,255,0.18)", width=0.8),
    ))
    for res in sensitivity:
        rr, cc = zip(*res.path)
        fig.add_trace(go.Scatter(x=cc, y=rr, mode="lines", line=dict(color=SENS, width=1.4),
                                 hoverinfo="skip", showlegend=False))
    if primary is not None:
        rr, cc = zip(*primary.path)
        fig.add_trace(go.Scatter(
            x=cc, y=rr, mode="lines", name="Primary flow path", line=dict(color=LAVA, width=3.2),
            customdata=primary.path_elevations_m,
            hovertemplate="row %{y}, col %{x}<br>%{customdata:.1f} m<extra>path</extra>",
        ))
        fig.add_trace(go.Scatter(x=[primary.end[1]], y=[primary.end[0]], mode="markers", name="Path end",
                                 marker=dict(symbol="x", size=12, color="#ffd166", line=dict(width=1))))
    if pending is not None:
        fig.add_trace(go.Scatter(x=[pending[1]], y=[pending[0]], mode="markers", name="Eruption source",
                                 marker=dict(symbol="star", size=16, color="#ff2d55",
                                             line=dict(color="white", width=1))))
    fig.update_layout(
        height=600, margin=dict(l=10, r=10, t=10, b=10), paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)", font=dict(color="#d6dbe2"),
        legend=dict(orientation="h", yanchor="bottom", y=1.01, x=0, bgcolor="rgba(0,0,0,0)"),
        xaxis=dict(title="Column (x, east →)", range=[-0.5, N_COLS - 0.5], showgrid=False, constrain="domain"),
        yaxis=dict(title="Row (y, south ↓)", range=[N_ROWS - 0.5, -0.5], showgrid=False,
                   scaleanchor="x", scaleratio=1),
    )
    return fig


def surface_figure(primary=None):
    fig = go.Figure(go.Surface(z=elevation, colorscale=TERRAIN_SCALE, showscale=False, opacity=0.97,
                               hovertemplate="row %{y}, col %{x}<br>%{z:.1f} m<extra></extra>"))
    if primary is not None:
        rr, cc = zip(*primary.path)
        fig.add_trace(go.Scatter3d(x=cc, y=rr, z=np.array(primary.path_elevations_m) + 12, mode="lines",
                                   line=dict(color=LAVA, width=7), name="Flow path"))
    fig.update_layout(
        height=600, margin=dict(l=0, r=0, t=0, b=0), paper_bgcolor="rgba(0,0,0,0)", font=dict(color="#d6dbe2"),
        scene=dict(xaxis_title="Column", yaxis_title="Row", zaxis_title="Elevation (m)",
                   yaxis=dict(autorange="reversed"), aspectmode="manual", aspectratio=dict(x=1, y=1, z=0.35),
                   camera=dict(eye=dict(x=1.4, y=1.4, z=0.9))),
        showlegend=False,
    )
    return fig


def profile_figure(primary):
    dist = [0.0]
    for a, b in zip(primary.path, primary.path[1:]):
        dist.append(dist[-1] + (math.sqrt(2) if a[0] != b[0] and a[1] != b[1] else 1.0))
    fig = go.Figure(go.Scatter(x=dist, y=primary.path_elevations_m, mode="lines", fill="tozeroy",
                               line=dict(color=LAVA, width=2.5), fillcolor="rgba(255,90,31,0.15)",
                               hovertemplate="%{x:.1f} units<br>%{y:.1f} m<extra></extra>"))
    fig.update_layout(
        height=230, margin=dict(l=10, r=10, t=10, b=10), paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)", font=dict(color="#d6dbe2"),
        xaxis=dict(title="Distance along path (grid units)", gridcolor="#1e2633"),
        yaxis=dict(title="Elevation (m)", gridcolor="#1e2633"),
    )
    return fig


# ---------------------------------------------------------------- header
st.markdown('<p class="lf-title">LavaFlow <span>AI</span> — Terrain Intelligence</p>', unsafe_allow_html=True)
st.markdown(
    '<p class="lf-sub">Deterministic downhill lava-pathway simulation on a synthetic volcanic grid, '
    "interpreted by a Meta model. A scientific demonstration — not a hazard forecast.</p>",
    unsafe_allow_html=True,
)

# ---------------------------------------------------------------- simulation panel
st.markdown('<p class="lf-panel-label">Simulation</p>', unsafe_allow_html=True)
controls, viz = st.columns([1, 3], gap="large")

with controls:
    with st.container(border=True):
        st.selectbox("Eruption source preset", list(PRESETS) + [CUSTOM], key="preset", on_change=apply_preset)
        c1, c2 = st.columns(2)
        c1.number_input("Row (y)", 0, N_ROWS - 1, step=1, key="src_row", on_change=mark_custom)
        c2.number_input("Column (x)", 0, N_COLS - 1, step=1, key="src_col", on_change=mark_custom)
        src = (int(st.session_state.src_row), int(st.session_state.src_col))
        st.caption(f"Source elevation: **{elevation[src]:.1f} m**")
        max_iter = st.number_input("Max iterations", 1, 10_000, DEFAULT_MAX_ITERATIONS, step=50,
                                   help="Hard cap on path steps (loop protection).")
        with_sens = st.checkbox("Trace 8 neighbouring sources (sensitivity)", value=True)
        if st.button("Run Simulation", type="primary", width="stretch"):
            run_simulation(src, int(max_iter), with_sens)

    st.caption(
        f"Grid: {N_ROWS}×{N_COLS} cells · elevation {elevation.min():.0f}–{elevation.max():.0f} m · "
        "D8 steepest descent"
    )

run = st.session_state.get("run")
primary = run["primary"] if run else None
sensitivity = run["sensitivity"] if run else []

with viz:
    tab2d, tab3d = st.tabs(["Elevation heatmap", "3D terrain"])
    with tab2d:
        st.plotly_chart(terrain_figure(primary, sensitivity, pending=src), width="stretch")
    with tab3d:
        st.plotly_chart(surface_figure(primary), width="stretch")

if primary is None:
    st.info("Choose an eruption source and press **Run Simulation** to compute a downhill flow path.")
else:
    if primary.source != src:
        st.caption(f"Showing results for source {list(primary.source)}. Press Run Simulation to update.")
    with st.container(border=True):
        st.markdown("#### Structured results")
        m = st.columns(6)
        m[0].metric("Source", f"({primary.source[0]}, {primary.source[1]})")
        m[1].metric("Source elevation", f"{primary.source_elevation_m:.1f} m")
        m[2].metric("Elevation change", f"{primary.elevation_change_m:.1f} m")
        m[3].metric("Path length", f"{primary.path_length_grid_units:.2f} u")
        m[4].metric("Steps", primary.steps)
        m[5].metric("End cell", f"({primary.end[0]}, {primary.end[1]})")
        st.markdown(f"**Termination:** {TERMINATION_LABELS[primary.termination]} · "
                    f"mean slope {primary.mean_slope_m_per_unit:.2f} m/unit · "
                    f"max single-step drop {primary.max_step_drop_m:.1f} m · "
                    f"straight-line displacement {primary.straight_line_distance_grid_units:.2f} u")
        if primary.termination == "max_iterations":
            st.warning("The iteration cap stopped the path before it reached a natural endpoint.")
        st.plotly_chart(profile_figure(primary), width="stretch")
        sens = run["payload"]["neighbour_sensitivity"]
        if sens:
            st.markdown(
                f"**Sensitivity:** {sens['neighbour_sources_traced']} neighbouring sources reached "
                f"{sens['distinct_end_cells']} distinct end cell(s); {sens['share_end_with_primary']} share the "
                f"primary end cell. Path lengths {sens['path_length_range_grid_units'][0]:.1f}–"
                f"{sens['path_length_range_grid_units'][1]:.1f} u."
            )
        with st.expander("Path coordinates and full structured payload (JSON)"):
            payload_json = json.dumps(run["payload"], indent=2)
            st.code(payload_json, language="json")
            st.download_button("Download JSON", payload_json, file_name="lavaflow_result.json",
                               mime="application/json")

# ---------------------------------------------------------------- AI analysis panel
st.markdown('<p class="lf-panel-label" style="margin-top:1.2rem">AI analysis · Meta Model API</p>',
            unsafe_allow_html=True)
with st.container(border=True):
    cfg = meta_client.get_config()
    if cfg["api_key"]:
        st.markdown(f'<span class="lf-badge lf-ok">Meta model configured · {cfg["model"]}</span>',
                    unsafe_allow_html=True)
    else:
        st.markdown('<span class="lf-badge lf-off">AI analysis unavailable · MODEL_API_KEY not set</span>',
                    unsafe_allow_html=True)
    st.caption(
        "The model receives only the computed JSON above and is instructed to ground every claim in it "
        "and never to estimate probabilities or risk. The flow path itself is computed without any AI."
    )
    can_run = bool(cfg["api_key"]) and primary is not None
    if st.button("Generate Meta AI analysis", disabled=not can_run):
        with st.spinner(f"Asking {cfg['model']} to interpret the simulation…"):
            st.session_state.analysis = meta_client.analyze(run["payload"])

    analysis = st.session_state.get("analysis")
    if not cfg["api_key"]:
        st.warning(
            "AI analysis is unavailable because no Meta Model API key is configured on the server. "
            "The simulator works fully without it. Add `MODEL_API_KEY` to `.env` and restart to enable it."
        )
    elif primary is None:
        st.caption("Run a simulation first.")
    elif analysis is not None:
        if analysis.available:
            st.markdown(analysis.text)
            if analysis.probability_language_flagged:
                st.warning("The response contains probability-like wording. This simulator cannot support "
                           "probabilistic claims; disregard any such statements.")
            usage = analysis.usage or {}
            st.caption(f"Generated by {analysis.model} via Meta Model API · "
                       f"{usage.get('input_tokens', '?')} input / {usage.get('output_tokens', '?')} output tokens. "
                       "AI-generated interpretation — verify against the computed values.")
        else:
            st.error(f"AI analysis unavailable: {analysis.reason}")

# ---------------------------------------------------------------- limitations
with st.container(border=True):
    st.markdown("#### Scientific limitations")
    st.markdown(
        """
- **Synthetic terrain.** The elevation grid is generated from analytic functions. It does not represent any real volcano.
- **Simplified gravity-driven paths.** Each path follows D8 steepest descent: one cell at a time to the steepest lower neighbour. Real lava spreads, branches, overtops barriers, and builds its own levees.
- **No rheology.** Viscosity, cooling, crystallisation, effusion rate, flow thickness, and volume are not modelled, so run-out distance is set only by topography.
- **Grid effects.** Results depend on resolution, the 8-direction connectivity, and tie-breaking. Paths stop in any pit, however shallow.
- **Not a hazard forecast.** No probabilities, risk levels, or timing are produced or implied. Do not use this for any safety decision.
        """
    )
