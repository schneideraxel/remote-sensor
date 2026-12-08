### CHIRPS rainfall client for source-specific download behavior
### AS 🐚🫧🪼🪸
### 08.12.2026 (Last update)

import gzip
import shutil
import time
from datetime import timedelta
from pathlib import Path

import numpy as np
import requests
import rasterio
from rasterio.features import geometry_window
from rasterio.windows import transform as window_transform
from rasterio.warp import transform
from shapely.errors import GEOSException
from shapely import wkt
from shapely.geometry import box
from shapely.validation import make_valid

from remote_sensor.aoi import AoiFeature, load_aoi_features, resolve_aoi_path
from remote_sensor.downloader import (
    DownloadRequest,
    RemoteSensorClient,
    iter_periods,
    period_label_for_frequency,
    parse_iso_date,
    retry_request,
    standard_output_row,
    write_standard_output_csv,
)


# --- CHIRPS configuration ---

CHIRPS_BASE_URL = "https://data.chc.ucsb.edu/products/CHIRPS-2.0"
REQUEST_TIMEOUT_SECONDS = 120
MAX_DOWNLOAD_ATTEMPTS = 3
INITIAL_BACKOFF_SECONDS = 2


class ChirpsClient(RemoteSensorClient):
    # --- Client metadata and main workflow ---

    source_id = "chirps"
    variable = "rainfall"
    unit = "mm"
    filename_variable = "rainfall"
    filename_source = "chirps"
    supported_frequencies = {"daily", "weekly", "monthly", "yearly"}
    supported_resolutions = {"best": "0.05deg", "low": "0.05deg"}

    def download(
        self,
        request: DownloadRequest,
        aoi_dir: Path,
        output_dir: Path,
    ) -> list[Path]:
        self.validate_common_request(request)
        aoi_path = resolve_aoi_path(aoi_dir, request.aoi_filename)
        aoi_features = load_aoi_features(
            aoi_path,
            request.unit_id,
            aoi_layer=request.aoi_layer,
        )
        print(f"AOI units: {len(aoi_features)}")

        output_path = self.build_output_path(request, output_dir)
        all_rows = []
        periods = iter_periods(request.years, request.frequency)
        for index, (period_start, period_end) in enumerate(periods, start=1):
            raster_path, message = self.get_period_raster(
                request,
                output_dir,
                period_start,
                period_end,
            )

            if raster_path is None:
                rows = self.missing_rows(request, aoi_features, period_start)
                status = f"missing ({message})" if message else "missing"
            else:
                rows = self.rows_from_raster(
                    request,
                    aoi_features,
                    period_start,
                    raster_path,
                )
                status = "ok"

            all_rows.extend(rows)
            period_label = period_label_for_frequency(request.frequency, period_start)
            print(f"[{index}/{len(periods)}] {period_label}: {status}")

        write_standard_output_csv(output_path, all_rows)
        print(f"Done. Wrote {len(all_rows)} row(s): {output_path}")
        return [output_path]

    # --- Raster download and cache handling ---

    def get_period_raster(
        self,
        request: DownloadRequest,
        output_dir: Path,
        period_start: str,
        period_end: str,
    ) -> tuple[Path | None, str | None]:
        if request.frequency == "weekly":
            return self.get_weekly_raster(request, output_dir, period_start, period_end)

        url = self.chirps_url(request.frequency, period_start)
        cache_path = self.build_cache_path(
            output_dir,
            self.cache_filename(request.frequency, period_start),
        )

        if request.cache and self.raster_is_readable(cache_path):
            return cache_path, None

        try:
            retry_request(lambda: self.download_valid_raster(url, cache_path))
        except requests.HTTPError as error:
            if error.response is not None and error.response.status_code in {401, 403}:
                raise
            if error.response is not None:
                return None, f"CHIRPS file unavailable: HTTP {error.response.status_code}"
            return None, "CHIRPS file unavailable"
        except requests.RequestException:
            return None, "CHIRPS download failed"
        except RuntimeError:
            return None, "downloaded CHIRPS raster is unreadable"

        return cache_path, None

    def get_weekly_raster(
        self,
        request: DownloadRequest,
        output_dir: Path,
        period_start: str,
        period_end: str,
    ) -> tuple[Path | None, str | None]:
        # Weekly rainfall is derived locally from daily CHIRPS rasters.
        cache_path = self.build_cache_path(
            output_dir,
            self.cache_filename(request.frequency, period_start),
        )

        daily_paths = []
        missing_dates = []
        current = parse_iso_date(period_start)
        end = parse_iso_date(period_end)
        while current <= end:
            daily_path, _ = self.get_daily_raster(request, output_dir, current.isoformat())
            if daily_path is None:
                missing_dates.append(current.isoformat())
            else:
                daily_paths.append(daily_path)
            current += timedelta(days=1)

        if missing_dates:
            return None, f"daily rasters unavailable: {', '.join(missing_dates)}"

        try:
            self.sum_rasters(daily_paths, cache_path)
        except (OSError, ValueError, rasterio.errors.RasterioError):
            return None, "could not build weekly CHIRPS raster"

        if not self.raster_is_readable(cache_path):
            return None, "Built weekly CHIRPS raster is not readable."

        return cache_path, None

    def get_daily_raster(
        self,
        request: DownloadRequest,
        output_dir: Path,
        period_start: str,
    ) -> tuple[Path | None, str | None]:
        url = self.chirps_url("daily", period_start)
        cache_path = self.build_cache_path(
            output_dir,
            self.cache_filename("daily", period_start),
        )

        if request.cache and self.raster_is_readable(cache_path):
            return cache_path, None

        try:
            retry_request(lambda: self.download_valid_raster(url, cache_path))
        except requests.HTTPError as error:
            if error.response is not None and error.response.status_code in {401, 403}:
                raise
            return None, f"CHIRPS file unavailable: {url} ({error})"
        except requests.RequestException as error:
            return None, f"CHIRPS download failed: {url} ({error})"
        except RuntimeError as error:
            return None, str(error)

        return cache_path, None

    def download_valid_raster(self, url: str, cache_path: Path) -> None:
        for attempt in range(1, MAX_DOWNLOAD_ATTEMPTS + 1):
            self.download_raster(url, cache_path)
            if self.raster_is_readable(cache_path):
                return

            if attempt < MAX_DOWNLOAD_ATTEMPTS:
                time.sleep(INITIAL_BACKOFF_SECONDS**attempt)

        raise RuntimeError(f"Downloaded CHIRPS file is not a readable raster: {url}")

    def download_raster(self, url: str, cache_path: Path) -> None:
        response = requests.get(url, timeout=REQUEST_TIMEOUT_SECONDS)
        response.raise_for_status()

        cache_path.parent.mkdir(parents=True, exist_ok=True)
        if url.endswith(".gz"):
            compressed_path = cache_path.with_suffix(cache_path.suffix + ".gz")
            compressed_path.write_bytes(response.content)
            with gzip.open(compressed_path, "rb") as source:
                with cache_path.open("wb") as target:
                    shutil.copyfileobj(source, target)
        else:
            cache_path.write_bytes(response.content)

    def raster_is_readable(self, raster_path: Path) -> bool:
        if not raster_path.exists() or raster_path.stat().st_size == 0:
            return False

        try:
            with rasterio.open(raster_path) as dataset:
                return (
                    dataset.width > 0
                    and dataset.height > 0
                    and dataset.count >= 1
                    and dataset.crs is not None
                )
        except (OSError, rasterio.errors.RasterioError):
            return False

    # --- CSV row extraction ---

    def rows_from_raster(
        self,
        request: DownloadRequest,
        aoi_features: list[AoiFeature],
        period_start: str,
        raster_path: Path,
    ) -> list[dict]:
        rows = []
        source_item_id = self.source_item_id(request.frequency, period_start)
        try:
            with rasterio.open(raster_path) as dataset:
                for feature in aoi_features:
                    value = self.dominant_pixel_value(dataset, feature.geometry_wkt)
                    rows.append(
                        standard_output_row(
                            request,
                            unit_id=feature.unit_id,
                            period_start=period_start,
                            variable=self.variable,
                            unit=self.unit,
                            resolution=self.source_resolution(request),
                            source_item_id=source_item_id,
                            value=value,
                        )
                    )
        except (OSError, rasterio.errors.RasterioError):
            return self.missing_rows(request, aoi_features, period_start)
        return rows

    def missing_rows(
        self,
        request: DownloadRequest,
        aoi_features: list[AoiFeature],
        period_start: str,
    ) -> list[dict]:
        return [
            standard_output_row(
                request,
                unit_id=feature.unit_id,
                period_start=period_start,
                variable=self.variable,
                unit=self.unit,
                resolution=self.source_resolution(request),
                source_item_id=self.source_item_id(request.frequency, period_start),
            )
            for feature in aoi_features
        ]

    # --- Geometry-to-raster extraction ---

    def dominant_pixel_value(
        self,
        dataset: rasterio.io.DatasetReader,
        geometry_wkt: str,
    ) -> float | None:
        # CHIRPS output uses the pixel with the largest overlap with the polygon.
        geometry = self.valid_geometry(geometry_wkt)
        if geometry.is_empty:
            return None
        if self.is_point_geometry(geometry):
            return self.dominant_point_pixel_value(dataset, geometry)

        try:
            window = geometry_window(dataset, [geometry], pad_x=0, pad_y=0)
        except ValueError:
            return None

        values = dataset.read(1, window=window, masked=True)
        transform = window_transform(window, dataset.transform)
        largest_overlap = 0.0
        selected_value = None
        for row_index in range(values.shape[0]):
            for column_index in range(values.shape[1]):
                value = values[row_index, column_index]
                if np.ma.is_masked(value) or not np.isfinite(value):
                    continue
                value = float(value)
                if self.is_nodata_value(dataset, value):
                    continue

                pixel_bounds = rasterio.transform.array_bounds(
                    1,
                    1,
                    transform * rasterio.Affine.translation(column_index, row_index),
                )
                try:
                    overlap_area = geometry.intersection(box(*pixel_bounds)).area
                except GEOSException:
                    overlap_area = make_valid(geometry).intersection(box(*pixel_bounds)).area
                if overlap_area > largest_overlap:
                    largest_overlap = overlap_area
                    selected_value = value

        return selected_value

    def dominant_point_pixel_value(
        self,
        dataset: rasterio.io.DatasetReader,
        geometry,
    ) -> float | None:
        pixel_counts: dict[tuple[int, int], int] = {}
        pixel_values: dict[tuple[int, int], float] = {}
        for x, y in self.point_coordinates(dataset, geometry):
            row_index, column_index = dataset.index(x, y)
            if not (
                0 <= row_index < dataset.height
                and 0 <= column_index < dataset.width
            ):
                continue

            value = next(dataset.sample([(x, y)], masked=True))[0]
            if np.ma.is_masked(value) or not np.isfinite(value):
                continue

            value = float(value)
            if self.is_nodata_value(dataset, value):
                continue

            pixel = (row_index, column_index)
            pixel_counts[pixel] = pixel_counts.get(pixel, 0) + 1
            pixel_values[pixel] = value

        if not pixel_counts:
            return None

        selected_pixel = max(
            sorted(pixel_counts),
            key=lambda pixel: pixel_counts[pixel],
        )
        return pixel_values[selected_pixel]

    def is_point_geometry(self, geometry) -> bool:
        return geometry.geom_type in {"Point", "MultiPoint"}

    def point_coordinates(
        self,
        dataset: rasterio.io.DatasetReader,
        geometry,
    ) -> list[tuple[float, float]]:
        points = [geometry] if geometry.geom_type == "Point" else list(geometry.geoms)
        coordinates = [(point.x, point.y) for point in points if not point.is_empty]
        if dataset.crs is None or str(dataset.crs).upper() in {"EPSG:4326", "OGC:CRS84"}:
            return coordinates

        xs, ys = transform(
            "EPSG:4326",
            dataset.crs,
            [coordinate[0] for coordinate in coordinates],
            [coordinate[1] for coordinate in coordinates],
        )
        return list(zip(xs, ys))

    def valid_geometry(self, geometry_wkt: str):
        geometry = wkt.loads(geometry_wkt)
        if geometry.is_valid:
            return geometry

        repaired = make_valid(geometry)
        if repaired.is_empty:
            return geometry.buffer(0)
        return repaired

    def is_nodata_value(
        self,
        dataset: rasterio.io.DatasetReader,
        value: float,
    ) -> bool:
        if dataset.nodata is not None:
            return bool(np.isclose(value, dataset.nodata))
        return value <= -9998

    def sum_rasters(self, raster_paths: list[Path], output_path: Path) -> None:
        with rasterio.open(raster_paths[0]) as first_dataset:
            profile = first_dataset.profile.copy()
            total = first_dataset.read(1, masked=True).astype("float32")

        for raster_path in raster_paths[1:]:
            with rasterio.open(raster_path) as dataset:
                total = total + dataset.read(1, masked=True).astype("float32")

        nodata = profile.get("nodata")
        if nodata is None:
            nodata = -9999.0
        profile.update(dtype="float32", compress="lzw", nodata=nodata)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        with rasterio.open(output_path, "w", **profile) as output:
            output.write(total.filled(nodata), 1)

    # --- CHIRPS URL and filename helpers ---

    def chirps_url(self, frequency: str, period_start: str) -> str:
        period = parse_iso_date(period_start)
        if frequency == "daily":
            return (
                f"{CHIRPS_BASE_URL}/global_daily/tifs/p05/{period.year}/"
                f"chirps-v2.0.{period:%Y.%m.%d}.tif.gz"
            )

        if frequency == "monthly":
            return (
                f"{CHIRPS_BASE_URL}/global_monthly/tifs/"
                f"chirps-v2.0.{period:%Y.%m}.tif.gz"
            )

        if frequency == "yearly":
            return (
                f"{CHIRPS_BASE_URL}/global_annual/tifs/"
                f"chirps-v2.0.{period:%Y}.tif"
            )

        raise ValueError(f"Unsupported CHIRPS frequency '{frequency}'.")

    def source_item_id(self, frequency: str, period_start: str) -> str | None:
        if frequency == "weekly":
            return None

        return self.chirps_url(frequency, period_start).rsplit("/", 1)[-1]

    def cache_filename(self, frequency: str, period_start: str) -> str:
        period = parse_iso_date(period_start)
        if frequency == "daily":
            time_label = period.strftime("%Y%m%d")
        elif frequency == "weekly":
            iso_year, iso_week, _ = period.isocalendar()
            time_label = f"{iso_year}W{iso_week:02d}"
        elif frequency == "monthly":
            time_label = period.strftime("%Y%m")
        elif frequency == "yearly":
            time_label = period.strftime("%Y")
        else:
            raise ValueError(f"Unsupported CHIRPS frequency '{frequency}'.")

        return f"rainfall_chirps_{frequency}_{time_label}.tif"
