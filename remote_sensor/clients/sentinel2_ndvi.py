### Sentinel-2 NDVI client using Sentinel Hub Process API rasters
### AS 🐚🫧🪼🪸
### 08.12.2026 (Last update)

import math
import os
import time
from dataclasses import dataclass
from hashlib import sha1
from pathlib import Path
from typing import Any

import numpy as np
import requests
import rasterio
from rasterio.mask import mask
from shapely import wkt
from shapely.geometry import box, mapping
from shapely.ops import unary_union
from shapely.validation import make_valid

from remote_sensor.aoi import AoiFeature, load_aoi_features, resolve_aoi_path
from remote_sensor.downloader import (
    DownloadRequest,
    RemoteSensorClient,
    iter_periods,
    period_label_for_frequency,
    standard_output_row,
    write_standard_output_csv,
)


# --- Sentinel Hub endpoints and request settings ---

TOKEN_URL = (
    "https://identity.dataspace.copernicus.eu/"
    "auth/realms/CDSE/protocol/openid-connect/token"
)
PROCESS_URL = "https://sh.dataspace.copernicus.eu/api/v1/process"
REQUEST_TIMEOUT_SECONDS = 300
MAX_RETRIES = 6
INITIAL_BACKOFF_SECONDS = 2
BEST_RESOLUTION_METERS = 10
LOW_RESOLUTION_METERS = 60
MAX_PROCESS_OUTPUT_PIXELS = 2500
NDVI_SCALE_FACTOR = 10_000
NDVI_NODATA_VALUE = -32_768

NDVI_LEAST_CLOUDY_EVALSCRIPT = """
//VERSION=3
const NDVI_SCALE = 10000;
const NDVI_NODATA = -32768;

function setup() {
  return {
    input: ["B04", "B08", "SCL", "dataMask"],
    output: { bands: 1, sampleType: "INT16" }
  };
}

function isValidScl(scl) {
  return scl === 4 || scl === 5 || scl === 6 || scl === 7;
}

function evaluatePixel(s) {
  if (s.dataMask === 0 || !isValidScl(s.SCL)) {
    return [NDVI_NODATA];
  }

  let denominator = s.B08 + s.B04;
  if (denominator === 0) {
    return [NDVI_NODATA];
  }

  let ndvi = (s.B08 - s.B04) / denominator;
  return [Math.round(ndvi * NDVI_SCALE)];
}
"""

NDVI_MEDIAN_EVALSCRIPT = """
//VERSION=3
const NDVI_SCALE = 10000;
const NDVI_NODATA = -32768;

function setup() {
  return {
    input: [{
      bands: ["B04", "B08", "SCL", "dataMask"]
    }],
    output: { bands: 1, sampleType: "INT16" },
    mosaicking: "ORBIT"
  };
}

function isValidScl(scl) {
  return scl === 4 || scl === 5 || scl === 6 || scl === 7;
}

function median(values) {
  values.sort(function(a, b) { return a - b; });
  let middle = Math.floor(values.length / 2);
  if (values.length % 2 === 1) {
    return values[middle];
  }
  return (values[middle - 1] + values[middle]) / 2;
}

function evaluatePixel(samples) {
  let validNdvi = [];

  for (let i = 0; i < samples.length; i++) {
    let sample = samples[i];
    if (sample.dataMask === 0 || !isValidScl(sample.SCL)) {
      continue;
    }

    let denominator = sample.B08 + sample.B04;
    if (denominator === 0) {
      continue;
    }

    validNdvi.push((sample.B08 - sample.B04) / denominator);
  }

  if (validNdvi.length === 0) {
    return [NDVI_NODATA];
  }

  return [Math.round(median(validNdvi) * NDVI_SCALE)];
}
"""


# --- Tile model ---

@dataclass(frozen=True)
class RasterTile:
    # Process API rasters are tiled to stay inside Sentinel Hub size limits.
    row: int
    column: int
    total_rows: int
    total_columns: int
    bounds: tuple[float, float, float, float]

    @property
    def id(self) -> str:
        return f"r{self.row:02d}_c{self.column:02d}"

    @property
    def geometry(self):
        return box(*self.bounds)


class Sentinel2NdviClient(RemoteSensorClient):
    # --- Client metadata and main workflow ---

    source_id = "sentinel2_ndvi"
    variable = "ndvi"
    unit = "index"
    filename_variable = "ndvi"
    filename_source = "sentinel2"
    supported_frequencies = {"daily", "weekly", "monthly", "yearly"}
    supported_resolutions = {"best": "10m", "low": "60m"}

    def download(
        self,
        request: DownloadRequest,
        aoi_dir: Path,
        output_dir: Path,
    ) -> list[Path]:
        self.validate_common_request(request)
        self.load_env_file()

        aoi_path = resolve_aoi_path(aoi_dir, request.aoi_filename)
        aoi_features = load_aoi_features(
            aoi_path,
            request.unit_id,
            aoi_layer=request.aoi_layer,
        )
        print(f"AOI units: {len(aoi_features)}")

        self.print_credentials_status()
        print("Sentinel Hub authentication: starting")
        token = self.get_token()
        print("Sentinel Hub authentication: ok")
        output_path = self.build_output_path(request, output_dir)
        all_rows = []
        periods = iter_periods(request.years, request.frequency)
        tiles = self.raster_tiles(aoi_features, request.resolution)
        print(f"Sentinel Hub raster tiles: {len(tiles)}")
        for index, (period_start, period_end) in enumerate(periods, start=1):
            (
                tile_rasters,
                cached_count,
                requested_count,
                skipped_count,
                requested_tile_rasters,
            ) = self.cached_or_request_rasters(
                request,
                output_dir,
                token,
                tiles,
                period_start,
                period_end,
            )
            rows = self.rows_from_rasters(
                request,
                aoi_features,
                period_start,
                tile_rasters,
            )
            rows, repaired_count, repair_skipped_count = self.repair_missing_rows(
                request,
                token,
                aoi_features,
                rows,
                tile_rasters,
                requested_tile_rasters,
                period_start,
                period_end,
            )
            all_rows.extend(rows)
            period_label = period_label_for_frequency(request.frequency, period_start)
            cache_status = f"cached={cached_count}, requested={requested_count}"
            if skipped_count:
                cache_status += f", skipped={skipped_count}"
            if repaired_count:
                cache_status += f", repaired={repaired_count}"
            if repair_skipped_count:
                cache_status += f", repair_skipped={repair_skipped_count}"
            print(f"[{index}/{len(periods)}] {period_label}: ok ({cache_status})")

        write_standard_output_csv(output_path, all_rows)
        print(f"Done. Wrote {len(all_rows)} row(s): {output_path}")
        return [output_path]

    # --- Credentials and authentication ---

    def load_env_file(self) -> None:
        # Lightweight .env reader so users do not need an extra dependency.
        env_path = Path(__file__).resolve().parents[2] / ".env"
        if not env_path.exists():
            return

        for line in env_path.read_text(encoding="utf-8").splitlines():
            line = line.strip()
            if not line or line.startswith("#") or "=" not in line:
                continue
            key, value = line.split("=", 1)
            os.environ.setdefault(key.strip(), value.strip().strip("\"'"))

    def print_credentials_status(self) -> None:
        has_client_id = bool(os.environ.get("SH_CLIENT_ID"))
        has_client_secret = bool(os.environ.get("SH_CLIENT_SECRET"))
        if has_client_id and has_client_secret:
            print("Sentinel Hub credentials: found")
        else:
            print("Sentinel Hub credentials: missing")

    def get_token(self) -> str:
        client_id = os.environ.get("SH_CLIENT_ID")
        client_secret = os.environ.get("SH_CLIENT_SECRET")
        if not client_id or not client_secret:
            raise EnvironmentError(
                "Sentinel Hub credentials are missing. Set SH_CLIENT_ID and "
                "SH_CLIENT_SECRET in your environment or in a local .env file."
            )

        response = requests.post(
            TOKEN_URL,
            headers={"Content-Type": "application/x-www-form-urlencoded"},
            data={
                "grant_type": "client_credentials",
                "client_id": client_id,
                "client_secret": client_secret,
            },
            timeout=REQUEST_TIMEOUT_SECONDS,
        )
        response.raise_for_status()
        return response.json()["access_token"]

    # --- Raster download and cache handling ---

    def cached_or_request_rasters(
        self,
        request: DownloadRequest,
        output_dir: Path,
        token: str,
        tiles: list[RasterTile],
        period_start: str,
        period_end: str,
    ) -> tuple[
        list[tuple[RasterTile, Path]],
        int,
        int,
        int,
        list[tuple[RasterTile, Path]],
    ]:
        # Each period may use several cached rasters, one per spatial tile.
        tile_rasters = []
        requested_tile_rasters = []
        cached_count = 0
        requested_count = 0
        skipped_count = 0
        for tile in tiles:
            cache_path = self.build_cache_path(
                output_dir,
                self.raster_cache_filename(
                    request,
                    period_start,
                    period_end,
                    tile,
                ),
            )
            if request.cache and cache_path.exists() and self.cached_raster_matches_tile(
                cache_path,
                tile,
                request,
            ):
                cached_count += 1
                tile_rasters.append((tile, cache_path))
                continue

            try:
                self.request_raster(
                    token,
                    request,
                    tile,
                    period_start,
                    period_end,
                    cache_path,
                    NDVI_LEAST_CLOUDY_EVALSCRIPT,
                )
            except RuntimeError as error:
                skipped_count += 1
                print(
                    f"Sentinel Hub warning: skipped {period_start} {tile.id}: {error}"
                )
                continue

            requested_count += 1
            tile_rasters.append((tile, cache_path))
            requested_tile_rasters.append((tile, cache_path))

        return (
            tile_rasters,
            cached_count,
            requested_count,
            skipped_count,
            requested_tile_rasters,
        )

    def cached_raster_matches_tile(
        self,
        cache_path: Path,
        tile: RasterTile,
        request: DownloadRequest,
    ) -> bool:
        # Older cache names could point to rasters for a different AOI tile.
        if not cache_path.exists() or cache_path.stat().st_size == 0:
            return False

        try:
            with rasterio.open(cache_path) as dataset:
                if (
                    dataset.width <= 0
                    or dataset.height <= 0
                    or dataset.count < 1
                    or dataset.crs is None
                ):
                    return False

                raster_bounds = (
                    dataset.bounds.left,
                    dataset.bounds.bottom,
                    dataset.bounds.right,
                    dataset.bounds.top,
                )
                expected_width, expected_height = self.output_size(
                    tile.bounds,
                    request.resolution,
                )
                expected_shape = (expected_width, expected_height)
                raster_shape = (dataset.width, dataset.height)
        except (OSError, rasterio.errors.RasterioError):
            return False

        return (
            self.bounds_are_close(raster_bounds, tile.bounds)
            and raster_shape == expected_shape
        )

    def bounds_are_close(
        self,
        actual_bounds: tuple[float, float, float, float],
        expected_bounds: tuple[float, float, float, float],
    ) -> bool:
        return all(
            math.isclose(actual, expected, abs_tol=1e-6)
            for actual, expected in zip(actual_bounds, expected_bounds)
        )

    def request_raster(
        self,
        token: str,
        request: DownloadRequest,
        tile: RasterTile,
        period_start: str,
        period_end: str,
        cache_path: Path,
        evalscript: str,
    ) -> None:
        payload = self.process_payload(request, tile, period_start, period_end, evalscript)
        current_token = token
        temporary_path = cache_path.with_suffix(cache_path.suffix + ".part")
        retried_http_500 = False
        for attempt in range(1, MAX_RETRIES + 1):
            try:
                response = requests.post(
                    PROCESS_URL,
                    headers={
                        "Authorization": f"Bearer {current_token}",
                        "Content-Type": "application/json",
                        "Accept": "image/tiff",
                    },
                    json=payload,
                    timeout=REQUEST_TIMEOUT_SECONDS,
                )

                if response.status_code == 200:
                    temporary_path.write_bytes(response.content)
                    if self.cached_raster_matches_tile(temporary_path, tile, request):
                        temporary_path.replace(cache_path)
                        return
                    temporary_path.unlink(missing_ok=True)
                    if attempt == MAX_RETRIES:
                        raise RuntimeError(
                            "downloaded raster was empty, corrupt, or had unexpected bounds"
                        )
                    time.sleep(INITIAL_BACKOFF_SECONDS**attempt)
                    continue
            except requests.RequestException as error:
                if attempt == MAX_RETRIES:
                    raise RuntimeError(
                        "Sentinel Hub raster download failed after retries: "
                        f"{error}"
                    ) from error
                time.sleep(INITIAL_BACKOFF_SECONDS**attempt)
                continue

            if response.status_code == 401:
                if attempt == MAX_RETRIES:
                    response.raise_for_status()
                current_token = self.get_token()
                continue

            if response.status_code == 429:
                time.sleep(INITIAL_BACKOFF_SECONDS**attempt)
                continue

            if response.status_code == 500 and not retried_http_500 and attempt < MAX_RETRIES:
                retried_http_500 = True
                time.sleep(INITIAL_BACKOFF_SECONDS**attempt)
                continue

            if response.status_code in {400, 403}:
                response.raise_for_status()

            raise RuntimeError(self.error_message(response))

        raise RuntimeError("Sentinel Hub raster request failed after retries.")

    def error_message(self, response: requests.Response) -> str:
        body = response.text.strip()
        if len(body) > 1000:
            body = body[:1000] + "..."
        if not body:
            body = "<empty response body>"
        return (
            f"Sentinel Hub raster request failed with HTTP "
            f"{response.status_code}: {body}"
        )

    # --- Sentinel Hub Process API payload ---

    def process_payload(
        self,
        request: DownloadRequest,
        tile: RasterTile,
        period_start: str,
        period_end: str,
        evalscript: str,
    ) -> dict[str, Any]:
        # The evalscript returns one scaled NDVI band with a local no-data code.
        width, height = self.output_size(tile.bounds, request.resolution)
        return {
            "input": {
                "bounds": {
                    "geometry": mapping(tile.geometry),
                    "properties": {
                        "crs": "http://www.opengis.net/def/crs/OGC/1.3/CRS84"
                    },
                },
                "data": [
                    {
                        "type": "sentinel-2-l2a",
                        "dataFilter": {
                            "timeRange": {
                                "from": f"{period_start}T00:00:00Z",
                                "to": f"{period_end}T23:59:59Z",
                            },
                            "mosaickingOrder": "leastCC",
                        },
                    }
                ],
            },
            "output": {
                "width": width,
                "height": height,
                "responses": [
                    {
                        "identifier": "default",
                        "format": {"type": "image/tiff"},
                    }
                ],
            },
            "evalscript": evalscript,
        }

    # --- CSV row extraction ---

    def rows_from_rasters(
        self,
        request: DownloadRequest,
        aoi_features: list[AoiFeature],
        period_start: str,
        tile_rasters: list[tuple[RasterTile, Path]],
    ) -> list[dict[str, Any]]:
        rows = []
        for feature in aoi_features:
            value = self.median_value(tile_rasters, feature.geometry_wkt)
            rows.append(
                standard_output_row(
                    request,
                    unit_id=feature.unit_id,
                    period_start=period_start,
                    variable=self.variable,
                    unit=self.unit,
                    resolution=self.source_resolution(request),
                    source_item_id=None,
                    value=value,
                )
            )
        return rows

    # --- Expensive median repair for only the cheap rasters that need it ---

    def repair_missing_rows(
        self,
        request: DownloadRequest,
        token: str,
        aoi_features: list[AoiFeature],
        rows: list[dict[str, Any]],
        tile_rasters: list[tuple[RasterTile, Path]],
        requested_tile_rasters: list[tuple[RasterTile, Path]],
        period_start: str,
        period_end: str,
    ) -> tuple[list[dict[str, Any]], int, int]:
        if not requested_tile_rasters:
            return rows, 0, 0

        missing_unit_ids = {
            str(row["unit_id"])
            for row in rows
            if row.get("value") is None
        }
        if not missing_unit_ids:
            return rows, 0, 0

        missing_features = [
            feature
            for feature in aoi_features
            if feature.unit_id in missing_unit_ids
        ]
        repair_tile_rasters = self.repair_tiles_for_features(
            missing_features,
            requested_tile_rasters,
        )
        if not repair_tile_rasters:
            return rows, 0, 0

        repaired_count = 0
        skipped_count = 0
        for tile, cache_path in repair_tile_rasters:
            try:
                self.request_raster(
                    token,
                    request,
                    tile,
                    period_start,
                    period_end,
                    cache_path,
                    NDVI_MEDIAN_EVALSCRIPT,
                )
            except RuntimeError as error:
                skipped_count += 1
                print(
                    f"Sentinel Hub warning: median repair skipped "
                    f"{period_start} {tile.id}: {error}"
                )
                continue

            repaired_count += 1

        if repaired_count == 0:
            return rows, repaired_count, skipped_count

        repaired_rows = self.rows_from_rasters(
            request,
            aoi_features,
            period_start,
            tile_rasters,
        )
        return repaired_rows, repaired_count, skipped_count

    def repair_tiles_for_features(
        self,
        aoi_features: list[AoiFeature],
        tile_rasters: list[tuple[RasterTile, Path]],
    ) -> list[tuple[RasterTile, Path]]:
        repair_tile_rasters = []
        for tile, raster_path in tile_rasters:
            for feature in aoi_features:
                geometry = make_valid(wkt.loads(feature.geometry_wkt))
                if self.geometry_uses_tile(geometry, tile):
                    repair_tile_rasters.append((tile, raster_path))
                    break
        return repair_tile_rasters

    def geometry_uses_tile(self, geometry, tile: RasterTile) -> bool:
        if geometry.is_empty:
            return False
        if self.is_point_geometry(geometry):
            return any(
                tile.geometry.covers(point)
                for point in self.point_geometries(geometry)
            )
        return geometry.intersects(tile.geometry)

    # --- Geometry-to-raster extraction ---

    def median_value(
        self,
        tile_rasters: list[tuple[RasterTile, Path]],
        geometry_wkt: str,
    ) -> float | None:
        # Polygons crossing tile boundaries combine valid pixels before the median.
        geometry = make_valid(wkt.loads(geometry_wkt))
        if geometry.is_empty:
            return None
        if self.is_point_geometry(geometry):
            return self.median_point_value(tile_rasters, geometry)

        feature_values = []
        for tile, raster_path in tile_rasters:
            if not geometry.intersects(tile.geometry):
                continue
            try:
                with rasterio.open(raster_path) as dataset:
                    raster_dtype = dataset.dtypes[0]
                    values, _ = mask(
                        dataset,
                        [mapping(geometry)],
                        crop=True,
                        filled=False,
                        all_touched=True,
                    )
            except (OSError, ValueError, rasterio.errors.RasterioError):
                continue

            data = np.ma.asarray(values[0])
            tile_values = data.compressed()
            tile_values = self.normalized_ndvi_values(tile_values, raster_dtype)
            if tile_values.size:
                feature_values.append(tile_values)

        if not feature_values:
            return None
        valid_values = np.concatenate(feature_values)
        valid_values = valid_values[np.isfinite(valid_values)]
        if valid_values.size == 0:
            return None
        return float(np.median(valid_values))

    def median_point_value(
        self,
        tile_rasters: list[tuple[RasterTile, Path]],
        geometry,
    ) -> float | None:
        values = []
        for tile, raster_path in tile_rasters:
            coordinates = [
                (point.x, point.y)
                for point in self.point_geometries(geometry)
                if tile.geometry.covers(point)
            ]
            if not coordinates:
                continue

            try:
                with rasterio.open(raster_path) as dataset:
                    raster_dtype = dataset.dtypes[0]
                    samples = list(dataset.sample(coordinates, masked=True))
                    sample_values = []
                    for sample in samples:
                        value = sample[0]
                        if np.ma.is_masked(value) or not np.isfinite(value):
                            continue
                        sample_values.append(float(value))
            except (OSError, rasterio.errors.RasterioError):
                continue

            valid_values = self.normalized_ndvi_values(
                np.array(sample_values, dtype="float32"),
                raster_dtype,
            )
            values.extend(valid_values.tolist())

        if not values:
            return None
        return float(np.median(np.array(values, dtype="float32")))

    def normalized_ndvi_values(
        self,
        values: np.ndarray,
        raster_dtype: str | None = None,
    ) -> np.ndarray:
        # Existing FLOAT32 cache is already NDVI; new INT16 cache stores NDVI * 10000.
        values = np.asarray(values, dtype="float32")
        values = values[np.isfinite(values)]
        if values.size == 0:
            return values

        dtype_name = (raster_dtype or "").lower()
        is_scaled_int_cache = (
            dtype_name.startswith("int")
            or dtype_name.startswith("uint")
            or np.any(values == NDVI_NODATA_VALUE)
            or np.nanmax(np.abs(values)) > 1.5
        )
        if is_scaled_int_cache:
            values = values[values != NDVI_NODATA_VALUE] / NDVI_SCALE_FACTOR

        return values[np.isfinite(values)]

    def is_point_geometry(self, geometry) -> bool:
        return geometry.geom_type in {"Point", "MultiPoint"}

    def point_geometries(self, geometry) -> list[Any]:
        if geometry.geom_type == "Point":
            return [geometry]
        return [point for point in geometry.geoms if not point.is_empty]

    # --- Spatial tiling ---

    def raster_tiles(
        self,
        aoi_features: list[AoiFeature],
        resolution: str,
    ) -> list[RasterTile]:
        # Split the full AOI extent only as much as needed for the chosen resolution.
        geometry = self.union_geometry(aoi_features)
        full_width, full_height = self.output_size(geometry.bounds, resolution)
        total_columns = max(1, math.ceil(full_width / MAX_PROCESS_OUTPUT_PIXELS))
        total_rows = max(1, math.ceil(full_height / MAX_PROCESS_OUTPUT_PIXELS))

        min_lon, min_lat, max_lon, max_lat = geometry.bounds
        lon_step = (max_lon - min_lon) / total_columns
        lat_step = (max_lat - min_lat) / total_rows
        tiles = []
        for row in range(total_rows):
            tile_max_lat = max_lat - row * lat_step
            tile_min_lat = max_lat - (row + 1) * lat_step
            for column in range(total_columns):
                tile_min_lon = min_lon + column * lon_step
                tile_max_lon = min_lon + (column + 1) * lon_step
                tile = RasterTile(
                    row=row + 1,
                    column=column + 1,
                    total_rows=total_rows,
                    total_columns=total_columns,
                    bounds=(tile_min_lon, tile_min_lat, tile_max_lon, tile_max_lat),
                )
                if geometry.intersects(tile.geometry):
                    tiles.append(tile)

        return tiles

    def union_geometry(self, aoi_features: list[AoiFeature]):
        geometries = [
            make_valid(wkt.loads(feature.geometry_wkt))
            for feature in aoi_features
        ]
        geometry = make_valid(unary_union(geometries))
        if geometry.is_empty:
            raise ValueError("AOI geometries are empty after validation.")
        return geometry

    # --- Resolution and filename helpers ---

    def output_size(
        self,
        bounds: tuple[float, float, float, float],
        resolution: str,
    ) -> tuple[int, int]:
        min_lon, min_lat, max_lon, max_lat = bounds
        resolution_meters = self.resolution_meters(resolution)
        center_latitude = (min_lat + max_lat) / 2
        meters_per_degree_latitude = 111_320
        meters_per_degree_longitude = max(
            1,
            meters_per_degree_latitude * math.cos(math.radians(center_latitude)),
        )
        width = max(
            1,
            math.ceil(
                (max_lon - min_lon)
                * meters_per_degree_longitude
                / resolution_meters
            ),
        )
        height = max(
            1,
            math.ceil(
                (max_lat - min_lat)
                * meters_per_degree_latitude
                / resolution_meters
            ),
        )
        return width, height

    def resolution_meters(self, resolution: str) -> int:
        if resolution == "low":
            return LOW_RESOLUTION_METERS
        return BEST_RESOLUTION_METERS

    def raster_cache_filename(
        self,
        request: DownloadRequest,
        period_start: str,
        period_end: str,
        tile: RasterTile,
    ) -> str:
        tile_signature = self.tile_cache_signature(tile, request.resolution)
        return (
            f"ndvi_sentinel2_{request.frequency}_{request.resolution}_"
            f"{period_start.replace('-', '')}_{period_end.replace('-', '')}_"
            f"{tile.id}_{tile_signature}.tif"
        )

    def tile_cache_signature(self, tile: RasterTile, resolution: str) -> str:
        width, height = self.output_size(tile.bounds, resolution)
        cache_key = "|".join(
            [
                *(f"{coordinate:.8f}" for coordinate in tile.bounds),
                str(width),
                str(height),
            ]
        )
        return sha1(cache_key.encode("utf-8")).hexdigest()[:12]
