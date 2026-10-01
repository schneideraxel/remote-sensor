# remote-sensor

A modular Python package for extracting open-source remotely sensed data for
your study locations. Each source has a client in `remote_sensor/clients/`,
with a shared download interface and CSV format. New clients will be added as
research needs grow.

## Setup

Requires Python 3.14.4 or later. From the project folder:

```sh
pip install -e .
# For GeoPackage inputs:
pip install -e '.[gis]'
```

Put AOI files in `aoi/` and credentials in a local `.env` file using
`.env.example` as a reference. Inputs, outputs and credentials are excluded
from Git.

## Usage

Adapt `main.py` or create a run script in `scripts/`:

```python
from remote_sensor import download

download(
    source="chirps",
    aoi_filename="villages.geojson",
    unit_id="villid",
    years="2022:2024",
    frequency="monthly",
    resolution="best",
    cache=True,
)
```

## Parameters

| Parameter | Options |
| --- | --- |
| `source` | Client name from the table below. |
| `aoi_filename` | File name in `aoi/`: GeoJSON (`.geojson` or `.json`), GeoPackage (`.gpkg`) or CSV with WKT geometry. The geometry column is detected automatically. |
| `unit_id` | Column identifying each study unit. |
| `years` | One year (`2024`), a list or tuple, a Python `range` or an inclusive string range (`"2022:2024"`). Requests cover complete years. |
| `frequency` | A supported frequency below. Weekly output uses ISO weeks and ISO week-years. |
| `resolution` | `"best"` (default) or `"low"`. |
| `cache` | `True` (default) reuses cached downloads. `False` downloads again but still writes cache files. |
| `output_filename` | Optional CSV file name in `output/`. |
| `aoi_layer` | Optional GeoPackage layer name. |

Use WGS84 longitude/latitude (`EPSG:4326`). Input files are not automatically
reprojected. Points, multipoints, polygons and multipolygons are supported.
Use one feature per unit: repeated identifiers are not automatically grouped.

## Sources

| `source` | Product / provider | Frequencies | `best` / `low` |
| --- | --- | --- | --- |
| `chirps` | CHIRPS rainfall | daily, weekly, monthly, yearly | 0.05 deg / 0.05 deg |
| `sentinel2_ndvi` | Sentinel-2 L2A / Copernicus Sentinel Hub | daily, weekly, monthly, yearly | 10 m / 60 m |
| `sentinel2_aws_ndvi` | Sentinel-2 L2A / Earth Search AWS | monthly | 10 m / 60 m |
| `modis_ndvi` | Terra MOD13Q1 v061 / NASA Earthdata | monthly, yearly | 250 m / 250 m |
| `landsat_ndvi` | Landsat 4-9 Collection 2 Level-2 / USGS M2M | monthly, yearly | 30 m / 30 m |

AWS also accepts `max_cloud_cover=100` (default), a scene cloud-cover threshold
from 0 to 100. It currently searches only `sentinel-2-c1-l2a`, so archive gaps
can produce missing values.

### Extraction

- **CHIRPS:** period rainfall total in mm from the dominant pixel: largest
  overlap for polygons, containing pixel for points or most points for multipoints.
- **Sentinel Hub:** spatial median of cloud-masked NDVI from a least-cloudy
  mosaic. Newly downloaded tiles with missing unit values are automatically
  retried using a temporal median, consuming additional quota.
- **AWS and Landsat:** median of valid sampled NDVI values pooled across scenes
  in the period, after cloud masking.
- **MODIS:** median of valid sampled values from overlapping 16-day composites.
  No separate quality-layer mask or weighting by days of overlap is applied.

NDVI extraction includes all pixels touched by polygons without area weighting.
Multipoints contribute one sample per point. A shared CSV format does not make
different sensors or compositing methods directly equivalent.

## Credentials

| Client | Environment variables |
| --- | --- |
| CHIRPS and Sentinel-2 AWS | None |
| Sentinel Hub | `SH_CLIENT_ID`, `SH_CLIENT_SECRET` from Copernicus Data Space |
| MODIS | `EARTHDATA_TOKEN` from NASA Earthdata, not a NASA developer API key |
| Landsat | `USGS_USERNAME`, `USGS_M2M_TOKEN`; approved M2M access required |

MODIS also accepts `EARTHDATA_USERNAME` and `EARTHDATA_PASSWORD` when no token
is set. Its HDF4 conversion requires this local GDAL environment, created from
the project folder with micromamba:

```sh
micromamba create -y -p .micromamba/hdf4 -c conda-forge gdal libgdal-hdf4
```

The downloader continues to run in your usual Python environment.

## Cache

Cache files default to `output/cache/`. Override this in `.env` or your shell:

```dotenv
REMOTE_SENSOR_CACHE_DIR=/path/to/cache
```

Blank uses the default; relative paths start at the project root. Files are not
moved automatically. All scripts using the same folder share its cache.

CHIRPS rasters, MODIS granules and Landsat scenes can be reused across AOIs.
Sentinel Hub caches period composites; AWS caches scene NDVI windows. These
require matching tile footprints and resolutions, so changing the AOI can
trigger new downloads. Metadata searches may still require internet access.

New Sentinel Hub caches use scaled `INT16` NDVI with 0.0001 precision. Existing
`FLOAT32` caches remain readable.

## Output

One CSV per request in `output/`, prefixed with the AOI file stem unless a
custom name is supplied. Reusing a file name overwrites the CSV.

Columns: `unit_id`, time columns, `frequency`, `source`, `source_item_id`,
`variable`, `unit`, `resolution` and `value`. No geometry is included.
Resolution records the actual value, not `best` or `low`.

| Frequency | Time columns |
| --- | --- |
| Daily | `year`, `month`, `day` |
| Weekly | `year`, `week` |
| Monthly | `year`, `month` |
| Yearly | `year` |

Missing observations are blank, not zero. Log status `ok` means processing
completed, not complete coverage. CHIRPS weekly totals may be partial when
daily files are unavailable; check the log. The CSV has no quality-status column.

## License

MIT
