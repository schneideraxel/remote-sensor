# remote-sensor

`remote-sensor` is a modular Python project for downloading open-source
remotely sensed data for AOI polygons and returning the results in a consistent
CSV format.

The goal is to make different data sources easier to use together. Each source
has its own client module, but the public download function and the final output
schema stay as standardized as possible across different kinds of remotely
sensed data.

CHIRPS rainfall, Sentinel-2 NDVI, and MODIS NDVI clients are available. The
package is meant to accommodate more sources over time and will grow as needed.

## Sources

- CHIRPS rainfall
- Sentinel-2 NDVI through Sentinel Hub
- MODIS NDVI through NASA Earthdata

## Folders

- `aoi/`: local AOI files, not tracked by Git
- `output/`: downloaded data, cache files, and CSV outputs, not tracked by Git
- `scripts/`: project-specific run scripts
- `remote_sensor/`: shared package code
- `remote_sensor/clients/`: one module per data source

## Example

```python
from remote_sensor import download

download(
    source="chirps",
    aoi_filename="example.geojson",
    unit_id="unit_id",
    years="2022:2024",
    frequency="monthly",
    resolution="best",
)
```

## Parameters

All sources use the same public `download(...)` function.

- `source`: source client to use
- `aoi_filename`: AOI file name inside `aoi/`
- `unit_id`: AOI column that identifies each polygon
- `years`: one year, a list/range of years, or a string range such as `"2002:2004"`
- `frequency`: requested output frequency
- `resolution`: `"best"` or `"low"`
- `cache`: reuse downloaded source files when available
- `output_filename`: optional custom CSV name
- `aoi_layer`: optional GeoPackage layer name

Accepted AOI files:

- `.geojson` / `.json`: GeoJSON feature collections
- `.csv`: must contain a WKT geometry column
- `.gpkg`: GeoPackage; use `aoi_layer` if the file has multiple layers

CSV WKT geometry columns are detected automatically. The program first looks
for common column names: `wkt`, `geometry`, or `geom`. If none are found, it
checks the first row for WKT-looking values.

Accepted `years` values:

```python
years=2024
years=[2020, 2021, 2022]
years=range(2020, 2025)
years="2020:2024"
```

Output frequencies:

- `daily`: output columns include `year`, `month`, `day`
- `weekly`: output columns include `year`, `week`; weeks use ISO week numbers
- `monthly`: output columns include `year`, `month`
- `yearly`: output columns include `year`

Source-specific support:

| source | variable | unit | frequencies | resolution options | credentials |
| --- | --- | --- | --- | --- | --- |
| `chirps` | rainfall | `mm` | `daily`, `weekly`, `monthly`, `yearly` | `best=0.05deg`, `low=0.05deg` | none |
| `sentinel2_ndvi` | NDVI | `index` | `daily`, `weekly`, `monthly`, `yearly` | `best=10m`, `low=60m` | `SH_CLIENT_ID`, `SH_CLIENT_SECRET` |
| `modis_ndvi` | NDVI | `index` | `monthly`, `yearly` | `best=250m`, `low=250m` | `EARTHDATA_TOKEN` |

How values are extracted:

- `chirps`: rainfall value from the CHIRPS pixel with the largest overlap with
  each AOI polygon
- `sentinel2_ndvi`: median valid NDVI pixels inside each AOI polygon
- `modis_ndvi`: median valid MOD13Q1 NDVI pixels from granules overlapping the
  requested period

## Credentials

Credentials are optional for some clients and required for others. Keep them in
a local `.env` file or in your shell environment, not in the repository.

- Sentinel-2 NDVI uses Sentinel Hub credentials:
  `SH_CLIENT_ID` and `SH_CLIENT_SECRET`
- MODIS NDVI searches NASA CMR metadata without credentials, but downloading
  MOD13Q1 files requires NASA Earthdata access. Use `EARTHDATA_TOKEN`.

See `.env.example` for the current variable names.

## Outputs

Final CSV files are written to `output/`. Downloaded source files are cached in
`output/cache/`.

The output is long format: one row per AOI unit, time period, source, and
variable. Standard columns are:

- `unit_id`
- time columns, depending on `frequency`
- `frequency`
- `source`
- `source_item_id`
- `variable`
- `unit`
- `resolution`
- `value`

## License

MIT
