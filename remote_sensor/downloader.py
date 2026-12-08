### Shared downloader interface, request model, output schema, and client dispatch
### AS 🐚🫧🪼🪸
### 08.12.2026 (Last update)

import csv
import os
from abc import ABC, abstractmethod
from collections.abc import Callable, Iterable, Mapping
from dataclasses import dataclass, field
from datetime import date, timedelta
from pathlib import Path
from typing import Any

import requests


def is_transient_request_error(error: requests.RequestException) -> bool:
    if isinstance(error, requests.HTTPError):
        return error.response is not None and error.response.status_code in {
            408, 429, 500, 502, 503, 504,
        }
    return isinstance(error, (
        requests.exceptions.Timeout,
        requests.exceptions.ConnectionError,
        requests.exceptions.ChunkedEncodingError,
    ))


def retry_request[T](operation: Callable[[], T]) -> T:
    try:
        return operation()
    except requests.RequestException as error:
        if not is_transient_request_error(error):
            raise
    return operation()


# --- Project paths and output schema ---

PROJECT_ROOT = Path(__file__).resolve().parent.parent
AOI_DIR = PROJECT_ROOT / "aoi"
OUTPUT_DIR = PROJECT_ROOT / "output"
DEFAULT_CACHE_DIR = OUTPUT_DIR / "cache"
ENV_FILE_LOADED = False

TIME_OUTPUT_COLUMNS = ["year", "week", "month", "day"]

STANDARD_OUTPUT_COLUMNS = [
    "unit_id",
    "frequency",
    "source",
    "source_item_id",
    "variable",
    "unit",
    "resolution",
    "value",
]


# --- Environment settings ---

def load_project_env_file() -> None:
    # Shared .env reader for settings needed before a source client is loaded.
    global ENV_FILE_LOADED
    if ENV_FILE_LOADED:
        return
    ENV_FILE_LOADED = True

    env_path = PROJECT_ROOT / ".env"
    if not env_path.exists():
        return

    for line in env_path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, value = line.split("=", 1)
        os.environ.setdefault(key.strip(), value.strip().strip("\"'"))


def cache_dir() -> Path:
    load_project_env_file()
    configured_path = os.environ.get("REMOTE_SENSOR_CACHE_DIR")
    if not configured_path:
        return DEFAULT_CACHE_DIR

    path = Path(configured_path).expanduser()
    if not path.is_absolute():
        path = PROJECT_ROOT / path
    return path


# --- Request model and client base class ---

# One request object is passed from the public function into each source client.
@dataclass(frozen=True)
class DownloadRequest:
    source: str
    aoi_filename: str
    unit_id: str
    years: tuple[int, ...]
    frequency: str
    aoi_layer: str | None = None
    resolution: str = "best"
    output_filename: str | None = None
    cache: bool = True
    source_options: dict[str, Any] = field(default_factory=dict)


class RemoteSensorClient(ABC):
    source_id: str
    variable: str
    unit: str
    filename_variable: str
    filename_source: str
    supported_frequencies: set[str]
    supported_resolutions: dict[str, str]

    # Source clients share validation, cache paths, and output filenames here.
    def validate_common_request(self, request: DownloadRequest) -> None:
        if request.frequency not in self.supported_frequencies:
            supported = ", ".join(sorted(self.supported_frequencies))
            raise ValueError(
                f"{self.source_id} does not support frequency "
                f"'{request.frequency}'. Supported frequencies: {supported}."
            )

        if request.resolution not in self.supported_resolutions:
            supported = ", ".join(sorted(self.supported_resolutions))
            raise ValueError(
                f"{self.source_id} does not support resolution "
                f"'{request.resolution}'. Supported resolutions: {supported}."
            )

    def source_resolution(self, request: DownloadRequest) -> str:
        return self.supported_resolutions[request.resolution]

    def build_output_path(self, request: DownloadRequest, output_dir: Path) -> Path:
        output_dir.mkdir(parents=True, exist_ok=True)
        filename = request.output_filename or self.default_output_filename(request)
        return output_dir / filename

    def build_cache_path(self, output_dir: Path, filename: str) -> Path:
        cache_root = cache_dir()
        cache_root.mkdir(parents=True, exist_ok=True)
        return cache_root / filename

    def build_output_path_for_period(
        self,
        request: DownloadRequest,
        output_dir: Path,
        period_start: str,
        period_end: str | None = None,
    ) -> Path:
        output_dir.mkdir(parents=True, exist_ok=True)
        filename = self.default_output_filename(
            request,
            period_start=period_start,
            period_end=period_end,
        )
        return output_dir / filename

    def default_output_filename(
        self,
        request: DownloadRequest,
        *,
        period_start: str | None = None,
        period_end: str | None = None,
    ) -> str:
        if period_start is None:
            time_label = years_label(request.years)
        else:
            period_end = period_end or period_start
            time_label = time_label_for_frequency(
                request.frequency,
                period_start,
                period_end,
            )
        return (
            f"{Path(request.aoi_filename).stem}_{self.filename_variable}_{self.filename_source}_"
            f"{request.frequency}_{time_label}.csv"
        )

    @abstractmethod
    def download(
        self,
        request: DownloadRequest,
        aoi_dir: Path,
        output_dir: Path,
    ) -> list[Path]:
        raise NotImplementedError


# --- Public download entry point ---

def download(
    source: str,
    aoi_filename: str,
    unit_id: str,
    years: int | str | range | list[int] | tuple[int, ...],
    frequency: str,
    aoi_layer: str | None = None,
    resolution: str = "best",
    output_filename: str | None = None,
    cache: bool = True,
    **source_options: Any,
) -> list[Path]:
    # Public entry point used by main.py and custom scripts.
    years = parse_years(years)
    print(f"Downloading {source}: {frequency}, years={years}, aoi={aoi_filename}")

    request = DownloadRequest(
        source=source,
        aoi_filename=aoi_filename,
        unit_id=unit_id,
        years=years,
        frequency=frequency,
        aoi_layer=aoi_layer,
        resolution=resolution,
        output_filename=output_filename,
        cache=cache,
        source_options=source_options,
    )

    client = get_client(source)
    return client.download(request, aoi_dir=AOI_DIR, output_dir=OUTPUT_DIR)


# --- Source registry ---

def get_client(source: str) -> RemoteSensorClient:
    # Register new data sources here.
    from remote_sensor.clients.chirps import ChirpsClient
    from remote_sensor.clients.landsat_ndvi import LandsatNdviClient
    from remote_sensor.clients.modis_ndvi import ModisNdviClient
    from remote_sensor.clients.sentinel2_aws_ndvi import Sentinel2AwsNdviClient
    from remote_sensor.clients.sentinel2_ndvi import Sentinel2NdviClient

    clients: dict[str, type[RemoteSensorClient]] = {
        "chirps": ChirpsClient,
        "landsat_ndvi": LandsatNdviClient,
        "modis_ndvi": ModisNdviClient,
        "sentinel2_aws_ndvi": Sentinel2AwsNdviClient,
        "sentinel2_ndvi": Sentinel2NdviClient,
    }

    try:
        client_type = clients[source]
    except KeyError as error:
        supported_sources = ", ".join(sorted(clients))
        raise ValueError(
            f"Unsupported source '{source}'. Supported sources: {supported_sources}."
        ) from error

    return client_type()


# --- Year and period helpers ---

def parse_iso_date(date_value: str) -> date:
    return date.fromisoformat(date_value)


def parse_years(years: int | str | range | list[int] | tuple[int, ...]) -> tuple[int, ...]:
    if isinstance(years, int):
        return (years,)

    if isinstance(years, str):
        if ":" in years:
            start, end = years.split(":", 1)
            return tuple(range(int(start), int(end) + 1))
        return (int(years),)

    parsed_years = tuple(sorted({int(year) for year in years}))
    if not parsed_years:
        raise ValueError("years must contain at least one year.")

    return parsed_years


def year_start(year: int) -> str:
    return date(year, 1, 1).isoformat()


def year_end(year: int) -> str:
    return date(year, 12, 31).isoformat()


def years_label(years: tuple[int, ...]) -> str:
    if len(years) == 1:
        return str(years[0])
    return f"{years[0]}_{years[-1]}"


def iter_periods(years: tuple[int, ...], frequency: str) -> list[tuple[str, str]]:
    # All clients iterate over the same standardized time periods.
    if frequency == "daily":
        periods = []
        for year in years:
            start = date(year, 1, 1)
            end = date(year, 12, 31)
            for offset in range((end - start).days + 1):
                period = (start + timedelta(days=offset)).isoformat()
                periods.append((period, period))
        return periods

    if frequency == "weekly":
        periods = []
        for year in years:
            last_iso_week = date(year, 12, 28).isocalendar().week
            for week in range(1, last_iso_week + 1):
                period_start = date.fromisocalendar(year, week, 1)
                period_end = date.fromisocalendar(year, week, 7)
                periods.append((period_start.isoformat(), period_end.isoformat()))
        return periods

    if frequency == "monthly":
        periods = []
        for year in years:
            for month in range(1, 13):
                period_start = date(year, month, 1)
                period_end = end_of_month(period_start)
                periods.append((period_start.isoformat(), period_end.isoformat()))
        return periods

    if frequency == "yearly":
        return [
            (date(year, 1, 1).isoformat(), date(year, 12, 31).isoformat())
            for year in years
        ]

    raise ValueError(f"Unsupported frequency '{frequency}'.")


def add_month(value: date) -> date:
    if value.month == 12:
        return date(value.year + 1, 1, 1)
    return date(value.year, value.month + 1, 1)


def end_of_month(value: date) -> date:
    return add_month(value) - timedelta(days=1)


def time_columns_for_frequency(
    frequency: str,
    period_start: str,
) -> dict[str, int]:
    parsed_start = parse_iso_date(period_start)
    iso_year, iso_week, _ = parsed_start.isocalendar()
    if frequency == "daily":
        return {
            "year": parsed_start.year,
            "month": parsed_start.month,
            "day": parsed_start.day,
        }

    if frequency == "weekly":
        return {
            "year": iso_year,
            "week": iso_week,
        }

    if frequency == "monthly":
        return {
            "year": parsed_start.year,
            "month": parsed_start.month,
        }

    if frequency == "yearly":
        return {
            "year": parsed_start.year,
        }

    raise ValueError(f"Unsupported frequency '{frequency}'.")


def time_label_for_frequency(
    frequency: str,
    period_start: str,
    period_end: str,
) -> str:
    parsed_start = parse_iso_date(period_start)
    parsed_end = parse_iso_date(period_end)

    if frequency == "daily":
        return parsed_start.strftime("%Y%m%d")

    if frequency == "weekly":
        iso_year, iso_week, _ = parsed_start.isocalendar()
        return f"{iso_year}W{iso_week:02d}"

    if frequency == "monthly":
        return parsed_start.strftime("%Y%m")

    if frequency == "yearly":
        return parsed_start.strftime("%Y")

    return f"{parsed_start:%Y%m%d}_{parsed_end:%Y%m%d}"


def period_label_for_frequency(frequency: str, period_start: str) -> str:
    parsed_start = parse_iso_date(period_start)
    if frequency == "daily":
        return parsed_start.strftime("%Y-%m-%d")
    if frequency == "weekly":
        iso_year, iso_week, _ = parsed_start.isocalendar()
        return f"{iso_year}-W{iso_week:02d}"
    if frequency == "monthly":
        return parsed_start.strftime("%Y-%m")
    if frequency == "yearly":
        return parsed_start.strftime("%Y")
    return period_start


# --- Standard CSV row writer ---

def standard_output_row(
    request: DownloadRequest,
    *,
    unit_id: str,
    period_start: str,
    variable: str,
    unit: str,
    resolution: str | None = None,
    source_item_id: str | None = None,
    value: float | int | None = None,
    extra_values: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    row = {
        "unit_id": unit_id,
        **time_columns_for_frequency(request.frequency, period_start),
        "frequency": request.frequency,
        "source": request.source,
        "source_item_id": source_item_id,
        "variable": variable,
        "unit": unit,
        "resolution": resolution,
        "value": value,
    }

    if extra_values:
        row.update(extra_values)

    return row


def write_standard_output_csv(
    output_path: Path,
    rows: Iterable[Mapping[str, Any]],
) -> Path:
    output_path.parent.mkdir(parents=True, exist_ok=True)

    rows = list(rows)
    time_columns = [
        column
        for column in TIME_OUTPUT_COLUMNS
        if any(column in row for row in rows)
    ]
    extra_columns = sorted(
        {
            column
            for row in rows
            for column in row
            if column not in STANDARD_OUTPUT_COLUMNS
            and column not in TIME_OUTPUT_COLUMNS
        }
    )
    fieldnames = ["unit_id"] + time_columns + STANDARD_OUTPUT_COLUMNS[1:] + extra_columns

    with output_path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)

    return output_path
