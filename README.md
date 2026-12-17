# LavaFlow AI

An open, reproducible lava-flow path benchmark for the 2018 eruption of Kīlauea, with an interactive 3D explorer and an AI layer that explains results.

The idea: start simulated lava paths at the real 2018 fissures, on terrain mapped *before* the eruption, and measure how well they match where the lava actually went. Terrain code makes the prediction. The language model only explains it.

> **Not a hazard forecast.** Nothing here estimates real-world risk, probability, or timing, and nothing here should guide safety decisions.

The project began as a submission to the Meta Global AI Developer Hackathon 2026 (Indie Developer track) and is now being developed into an open-source research tool.

## Status

| Area | Status |
| --- | --- |
| Synthetic terrain, D8 flow paths, neighbour sensitivity, 2D/3D Streamlit demo | **Working**, unit-tested |
| LLM explanation client (OpenAI-compatible, Groq by default) | **Implemented**, tested with mocked HTTP; live call not yet verified |
| Kīlauea data pipeline (pre-eruption DEM, 2018 flow outlines) | In progress |
| Benchmark scoring (hit rate, false alarm, Jaccard overlap) | In progress |
| FastAPI backend and 3D web app | In progress |
| Multi-path model, CNN emulator | Planned |

See [docs/ROADMAP.md](docs/ROADMAP.md) and [docs/DATA_SOURCES.md](docs/DATA_SOURCES.md).

## Repository layout

```
lavaflow/        core library: terrain, D8 flow paths, report payload, llm/ client
data/            download and preprocessing scripts (raw/ and processed/ are gitignored)
benchmark/       scoring code and results
api/             FastAPI backend (planned)
web/             3D frontend (planned)
docs/            roadmap and data sources
app.py           legacy Streamlit demo on synthetic terrain
tests/           pytest suite
```

## The current prototype (synthetic terrain)

1. **Generates a deterministic volcanic elevation grid** (100 × 100 cells). It includes a stratovolcano cone, a summit crater breached to the south-south-east, five radial erosion valleys, a parasitic cone, a closed basin, and a regional tilt.
2. **Traces a downhill flow path** from any eruption source cell using D8 steepest descent, with an explicit iteration cap and loop protection. Optionally, it traces paths from the 8 neighbouring cells to show how sensitive the result is to the exact source position.
3. **Visualizes** the result on an interactive Plotly elevation heatmap with contours, a 3D surface view, and an elevation profile along the path.
4. **Extracts structured results**: source elevation, path coordinates, elevation change, path length in grid units, straight-line displacement, mean slope, and the termination reason (local minimum, grid boundary, loop, or iteration cap).
5. **Sends the structured JSON to an LLM** (any OpenAI-compatible provider; Groq by default), which explains how the terrain shaped the path, what the result means within the model, and its limitations. The model is instructed to ground every claim in the supplied numbers and never to produce probabilities. The UI also flags any probability-like wording that slips through.

The flow path is computed entirely by deterministic code. The LLM only interprets results; it never computes them.

### Architecture

```
app.py                    Streamlit UI (simulation panel, AI panel, limitations)
lavaflow/
  terrain.py              Deterministic synthetic terrain + feature metadata
  flow.py                 D8 steepest-descent path tracing, termination logic, sensitivity
  report.py               Builds the structured JSON payload (results + terrain context)
  llm/client.py           Provider-agnostic LLM client (OpenAI-compatible)
tests/
  test_flow.py            Path correctness, termination, determinism
  test_llm_client.py      Request shape, no-key behaviour, error handling (mocked HTTP)
```

Data flow:

```
generate_terrain() ──► trace_flow_path() ──► build_analysis_payload() ──► llm.analyze()
        │                     │                        │                          │
        └──── Plotly heatmap / 3D / profile ◄──────────┘          Markdown interpretation panel
```

The LLM API key is read from the server environment (`.env`) inside the Streamlit Python process. It is never sent to the browser.

### Algorithms

#### Terrain (`lavaflow/terrain.py`)

The grid is built only from analytic functions; no random numbers are used, so every run produces exactly the same terrain:

- **Cone:** `1800 · (1 − r/42)^1.6` m above a 300 m base. This gives a concave-up stratovolcano profile.
- **Summit crater:** a parabolic bowl 140 m deep inside a radius of 5 cells. The bowl is breached by a notch at a bearing of 165°, so lava from the crater floor can drain out.
- **Radial valleys:** five Gaussian trenches at bearings 20°, 95°, 165°, 230°, and 300°. They are deepest mid-flank and taper smoothly to zero at the cone's edge, so they don't create artificial pits.
- **Parasitic cone:** at (row 28, col 74). **Closed basin:** a 90 m depression centred at (80, 22).
- **Regional tilt:** about 240 m of descent toward the south-east, plus ±2.5 m of sinusoidal texture.

Row 0 is the northern edge and column 0 is the western edge. One cell is one grid unit.

#### Flow path (`lavaflow/flow.py`)

D8 steepest descent:

1. From the current cell, check all 8 neighbours. The slope to each is `(z_current − z_neighbour) / d`, where `d = 1` for edge neighbours and `√2` for diagonals.
2. Move to the neighbour with the largest **strictly positive** slope. Ties are broken deterministically by a fixed neighbour order (N, NE, E, SE, S, SW, W, NW).
3. Stop when:
   - `grid_boundary`: the current cell is on the grid edge (the flow leaves the modelled domain);
   - `local_minimum`: no neighbour is strictly lower (a pit or flat);
   - `loop_detected`: the next cell was already visited. This is a defensive check; strict descent makes revisits impossible;
   - `max_iterations`: the explicit step cap was reached (default 1000).

Because every move strictly lowers the elevation, a path can never revisit a cell, so it always ends within at most `rows × cols` steps. The tests check this for a sweep of source cells across the whole grid.

### AI explanation layer

`lavaflow/llm/client.py` calls any OpenAI-compatible Chat Completions API with plain `requests`.

| Setting | Default |
| --- | --- |
| `LLM_API_KEY` | none (AI features are off without it) |
| `LLM_BASE_URL` | `https://api.groq.com/openai/v1` |
| `LLM_MODEL` | `openai/gpt-oss-120b` |

**Grounding rules** sent as the system prompt:
- Quote the specific computed numbers.
- Never state probabilities, risk levels, or likelihoods.
- Don't invent features.
- Describe the terrain only as the payload does (synthetic or real).

**Without a key:** the simulator works fully. The AI panel is labelled *unavailable* and no substitute text is shown. API errors are displayed as errors.

A live call to the provider has not yet been verified in this repo; the client is tested against mocked HTTP responses.

## Setup

Requires Python 3.10+.

```bash
git clone https://github.com/shreyakembhavi/LavaFlow-AI.git && cd LavaFlow-AI
python -m venv .venv
# Windows: .venv\Scripts\activate    macOS/Linux: source .venv/bin/activate
pip install -r requirements.txt

cp .env.example .env        # Windows: copy .env.example .env
# optional: set LLM_API_KEY to enable AI explanations

streamlit run app.py        # legacy demo at http://localhost:8501
python -m pytest            # tests
ruff check .                # lint
```

## Known limitations

- **Synthetic terrain:** analytic functions only; not a real DEM and not any real volcano.
- **Simplified gravity-driven paths:** a single steepest-descent line. Real lava spreads laterally, branches, ponds, overtops barriers, and builds levees.
- **No rheology or thermal modelling:** viscosity, cooling, crystallisation, effusion rate, volume, and flow thickness are not modelled. Run-out distance is set only by topography.
- **Grid artefacts:** results depend on resolution, 8-direction connectivity, and tie-breaking. Paths stop in any pit, however shallow. No depression filling is done.
- **AI interpretation is AI-generated:** it is instructed to stay grounded in the data, but always check it against the computed numbers.
- **Not a real volcanic hazard forecast:** no probabilities, risk levels, or timing are produced or implied.

## License

[MIT](LICENSE)
