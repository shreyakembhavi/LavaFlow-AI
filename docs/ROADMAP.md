# Roadmap

LavaFlow AI started as a hackathon prototype on a synthetic volcano. v1 moves it to real terrain
and an open benchmark.

## v1 (target: end of December 2026)

1. **Housekeeping**: new folder layout, provider-agnostic LLM client, CI, docs.
2. **Kīlauea data pipeline**: download the pre-eruption Copernicus GLO-30 DEM and the USGS 2018
   flow outlines and fissures; clip and reproject them onto one grid.
3. **Benchmark and scoring**: hit rate, false-alarm rate and Jaccard overlap between a predicted
   area and the real 2018 flows.
4. **Models**: D8 steepest descent on the real DEM, then a multi-path version (many slightly
   varied paths that add up to a likely-lava area).
5. **API**: FastAPI backend on Railway that runs the model and calls the LLM server-side.
6. **3D web app**: the explorer, built from the approved design concept.
7. **Deploy and write-up**: public site, README, and a short technical write-up of the results.

## v2

- A CNN emulator trained on simulated flows over other volcanic terrains, with the 2018 lower
  East Rift Zone held out completely, then scored on the same Kīlauea 2018 benchmark.
- A literature review before any claim of novelty, then an arXiv technical report and a
  workshop submission if the results support it.
