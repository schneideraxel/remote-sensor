### Example entry point for running a remote-sensor download request
### AS 🐚🫧🪼🪸
### 05.04.2026 (Last update)

from remote_sensor import download


def main() -> None:
    download(
        source="chirps",
        aoi_filename="example.geojson",
        unit_id="villid",
        years=2024,
        frequency="monthly",
        resolution="best",
        cache=True,
    )


if __name__ == "__main__":
    main()
