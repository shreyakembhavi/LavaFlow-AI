# LavaFlow AI — Terrain Intelligence

An interactive scientific demonstration that simulates simplified downhill lava-flow pathways across a synthetic volcanic terrain, then uses a **Meta model** (via the Meta Model API) to interpret the computed results.

Built for the Meta Global AI Developer Hackathon (Indie Developer track).

> **Not a hazard forecast.** The terrain is synthetic and the flow model is purely geometric. Nothing here estimates real-world risk, probability, or timing.

## Project status

| Component | Status |
| --- | --- |
| Terrain generation, flow-path simulation, 2D/3D visualization | **Working**; covered by unit tests |
| Meta Model API analysis | **Implemented but not yet verified with a real response.** API credentials had not arrived by the submission deadline. |

What has and hasn't been verified for the Meta integration:

- The endpoint, auth header, and request format follow the official Meta Model API docs.
- A live request to `https://api.meta.ai/v1/responses` with an invalid key returned `HTTP 401`. This confirms the endpoint is reachable and that the app shows the error instead of a fake answer.
- Request construction, response parsing, no-key behaviour, and error handling are unit-tested against mocked HTTP responses.
- **Not verified:** a successful authenticated call and parsing of a real model response. Until a key is configured, the app labels AI analysis as *unavailable* and shows no AI-generated text.

---

## What it does

1. **Generates a deterministic volcanic elevation grid** (100 × 100 cells). It includes a stratovolcano cone, a summit crater breached to the south-south-east, five radial erosion valleys, a parasitic cone, a closed basin, and a regional tilt.
2. **Traces a downhill flow path** from any eruption source cell using D8 steepest descent, with an explicit iteration cap and loop protection. Optionally, it traces paths from the 8 neighbouring cells to show how sensitive the result is to the exact source position.
3. **Visualizes** the result on an interactive Plotly elevation heatmap with contours, a 3D surface view, and an elevation profile along the path.
4. **Extracts structured results**: source elevation, path coordinates, elevation change, path length in grid units, straight-line displacement, mean slope, and the termination reason (local minimum, grid boundary, loop, or iteration cap).
5. **Sends the structured JSON to a Meta model**, which explains how the terrain shaped the path, what the result means within the model, and its limitations. The model is instructed to ground every claim in the supplied numbers and never to produce probabilities. The UI also flags any probability-like wording that slips through.

The flow path is computed entirely by deterministic code. The LLM only interprets results; it never computes them.

## Architecture

```
app.py                    Streamlit UI (simulation panel, AI panel, limitations)
lavaflow/
  terrain.py              Deterministic synthetic terrain + feature metadata
  flow.py                 D8 steepest-descent path tracing, termination logic, sensitivity
  report.py               Builds the structured JSON payload (results + terrain context)
  meta_client.py          Server-side Meta Model API client (Responses API)
tests/
  test_flow.py            Path correctness, termination, determinism
  test_meta_client.py     Request shape, no-key behaviour, error handling (mocked HTTP)
```

Data flow:

```
generate_terrain() ──► trace_flow_path() ──► build_analysis_payload() ──► meta_client.analyze()
        │                     │                        │                          │
        └──── Plotly heatmap / 3D / profile ◄──────────┘          Markdown interpretation panel
```

The API key is read from the server environment (`.env`) inside the Streamlit Python process. It is never sent to the browser.

## Algorithms

### Terrain (`lavaflow/terrain.py`)

The grid is built only from analytic functions; no random numbers are used, so every run produces exactly the same terrain:

- **Cone:** `1800 · (1 − r/42)^1.6` m above a 300 m base. This gives a concave-up stratovolcano profile.
- **Summit crater:** a parabolic bowl 140 m deep inside a radius of 5 cells. The bowl is breached by a notch at a bearing of 165°, so lava from the crater floor can drain out.
- **Radial valleys:** five Gaussian trenches at bearings 20°, 95°, 165°, 230°, and 300°. They are deepest mid-flank and taper smoothly to zero at the cone's edge, so they don't create artificial pits.
- **Parasitic cone:** at (row 28, col 74). **Closed basin:** a 90 m depression centred at (80, 22).
- **Regional tilt:** about 240 m of descent toward the south-east, plus ±2.5 m of sinusoidal texture.

Row 0 is the northern edge and column 0 is the western edge. One cell is one grid unit.

### Flow path (`lavaflow/flow.py`)

D8 steepest descent:

1. From the current cell, check all 8 neighbours. The slope to each is `(z_current − z_neighbour) / d`, where `d = 1` for edge neighbours and `√2` for diagonals.
2. Move to the neighbour with the largest **strictly positive** slope. Ties are broken deterministically by a fixed neighbour order (N, NE, E, SE, S, SW, W, NW).
3. Stop when:
   - `grid_boundary`: the current cell is on the grid edge (the flow leaves the modelled domain);
   - `local_minimum`: no neighbour is strictly lower (a pit or flat);
   - `loop_detected`: the next cell was already visited. This is a defensive check; strict descent makes revisits impossible;
   - `max_iterations`: the explicit step cap was reached (default 1000).

Because every move strictly lowers the elevation, a path can never revisit a cell, so it always ends within at most `rows × cols` steps. The tests check this for a sweep of source cells across the whole grid.

## Meta model integration

The integration follows the official [Meta Model API docs](https://llama.developer.meta.com/docs/quickstart):

| Item | Value |
| --- | --- |
| Endpoint | `POST https://api.meta.ai/v1/responses` (Responses API) |
| Auth | `Authorization: Bearer $MODEL_API_KEY` |
| Default model | `muse-spark-1.3` (see the [models page](https://llama.developer.meta.com/docs/models)) |
| Request | `model`, `instructions` (grounding rules), `input` (JSON payload), `reasoning.effort: "low"`, `max_output_tokens`, `store: false` |
| Response parsing | Concatenates `output_text` blocks from `message` items in `output` |

It uses plain `requests`, so no SDK dependency is needed. You can override the model and base URL with `META_MODEL` and `META_API_BASE_URL`.

**Grounding rules** sent as `instructions`:
- Quote the specific computed numbers.
- Never state probabilities, risk levels, or likelihoods.
- Don't invent features.
- Don't link the terrain to any real volcano.

The payload also describes the source and end cells: distance and bearing from the summit, the nearest radial valley, distances to the basin and parasitic cone, and local relief. This lets the model explain *why* a path went where it did, using real geometry.

**Without credentials:** the simulator works fully. The AI panel is clearly labelled *unavailable*, the button is disabled, and no substitute text is ever shown. API errors (such as a 401) are displayed as errors, not replaced by a fake response.

## Setup

Requires Python 3.10+ (tested on Python 3.14).

```bash
git clone <this-repo> lavaflow-ai && cd lavaflow-ai
python -m venv .venv
# Windows: .venv\Scripts\activate    macOS/Linux: source .venv/bin/activate
pip install -r requirements.txt

cp .env.example .env        # Windows: copy .env.example .env
# edit .env and set MODEL_API_KEY=<your Meta Model API key>

streamlit run app.py
```

Open http://localhost:8501.

Run the tests:

```bash
python -m pytest -q
```

## Demo instructions

1. Start the app. Pick the preset **Summit crater (breached to SSE)** and press **Run Simulation**. The path leaves the crater through the breach, follows the 165° valley, and exits at the southern grid boundary.
2. Switch to **South-west flank (toward closed basin)** and run it. The path ends at a **local minimum** inside the closed basin.
3. Keep **Trace 8 neighbouring sources** on to see the sensitivity paths (pale lines). Note how many distinct end cells they reach.
4. Open the **3D terrain** tab to see the path draped on the surface.
5. With `MODEL_API_KEY` configured, press **Generate Meta AI analysis** for a grounded interpretation that cites the computed values. Without a key, the panel shows *AI analysis unavailable* and the button is disabled.
6. Enter custom row/column values, for example an edge cell, to see immediate boundary termination. Lower **Max iterations** to 5 to see the iteration cap trigger.

## Known limitations

- **Synthetic terrain:** analytic functions only; not a real DEM and not any real volcano.
- **Simplified gravity-driven paths:** a single steepest-descent line. Real lava spreads laterally, branches, ponds, overtops barriers, and builds levees.
- **No rheology or thermal modelling:** viscosity, cooling, crystallisation, effusion rate, volume, and flow thickness are not modelled. Run-out distance is set only by topography.
- **Grid artefacts:** results depend on resolution, 8-direction connectivity, and tie-breaking. Paths stop in any pit, however shallow. No depression filling is done.
- **AI interpretation is AI-generated:** it is instructed to stay grounded in the data, but always check it against the computed numbers.
- **Not a real volcanic hazard forecast:** no probabilities, risk levels, or timing are produced or implied.

## License

[MIT](LICENSE)
