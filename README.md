# remote-sensor

Python tools for downloading remotely sensed data for AOI polygons and writing
standardized CSV outputs.

The program is built as a modular downloader. Each data source has its own
client, while the public interface and final CSV structure stay as standardized
as possible across different types of remotely sensed data.

CHIRPS rainfall and Sentinel-2 NDVI are the first two clients. The package is
meant to accommodate more sources over time and will grow on a need basis.

## Sources

- CHIRPS rainfall
- Sentinel-2 NDVI through Sentinel Hub

## Folders

- `aoi/`: local AOI files, not tracked by Git
- `output/`: downloaded data, cache files, and CSV outputs, not tracked by Git
- `scripts/`: project-specific run scripts
- `remote_sensor/`: package code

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

Sentinel Hub credentials should be set in a local `.env` file or in the shell:

```text
SH_CLIENT_ID=
SH_CLIENT_SECRET=
```

## License

MIT
