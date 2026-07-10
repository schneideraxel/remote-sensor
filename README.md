# remote-sensor

`remote-sensor` is a small Python project for downloading remotely sensed data
for a set of AOI polygons and returning the results in a consistent CSV format.

The goal is to make different data sources easier to use together. Each source
has its own client module, but the public download function and the final output
schema stay as standardized as possible across different kinds of remotely
sensed data.

CHIRPS rainfall, Sentinel-2 NDVI, and MODIS NDVI are the first clients. The package is
meant to accommodate more sources over time and will grow on a need basis.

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

Some clients may require credentials or API settings. Keep local secrets in a
`.env` file or in your shell environment, not in the repository.

For Earthdata-based clients, use an Earthdata user token when possible.

See `.env.example` for the variables currently used by the available clients.

## License

MIT
