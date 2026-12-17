# Data sources (planned, not yet downloaded)

| Dataset | What it is | Role | Licence / notes |
| --- | --- | --- | --- |
| [Copernicus DEM GLO-30](https://dataspace.copernicus.eu/explore-data/data-collections/copernicus-contributing-missions/collections-description/COP-DEM) | 30 m global elevation model from TanDEM-X data acquired 2011–2015 | Pre-eruption "before" terrain for the benchmark | Free licence. Redistribution must credit DLR, Airbus, the European Union and ESA. |
| [USGS geospatial database of the 2018 lower East Rift Zone eruption](https://www.usgs.gov/data/geospatial-database-2018-lower-east-rift-zone-eruption-kilauea-volcano-hawaii) (DOI 10.5066/P9S7UQKQ) | Mapped flow outlines and fissures from the 2018 eruption | Ground truth for scoring; vent locations | USGS data release, public domain. |
| [USGS Kīlauea DEM from July 2019 lidar](https://catalog.data.gov/dataset/digital-elevation-model-of-kilauea-volcano-hawaii-based-on-july-2019-airborne-lidar-survey) (DOI 10.5066/P9F1ZU8O) | 1 m bare-earth elevation | Display only: it was captured after the eruption, so it already contains the 2018 lava and must not be used to test predictions | USGS data release, public domain. |

A higher-resolution pre-eruption lidar DEM for the area has not been confirmed as publicly
available, so GLO-30 is the "before" terrain for v1.
