### Sentinel-2 NDVI client using Earth Search STAC and AWS-hosted COGs
### AS 🐚🫧🪼🪸
### 08.12.2026 (Last update)

import math
import re
from dataclasses import dataclass
from hashlib import sha1
from pathlib import Path
from typing import Any

import numpy as np
import requests
import rasterio
from rasterio.enums import Resampling
from rasterio.mask import mask
from rasterio.warp import transform, transform_bounds, transform_geom
from rasterio.windows import Window, bounds as window_bounds, from_bounds
from shapely import wkt
from shapely.geometry import box
from shapely.ops import unary_union
from shapely.validation import make_valid

from remote_sensor.aoi import AoiFeature, load_aoi_features, resolve_aoi_path
from remote_sensor.downloader import (
    DownloadRequest,
    RemoteSensorClient,
    iter_periods,
    is_transient_request_error,
    period_label_for_frequency,
    retry_request,
    standard_output_row,
    write_standard_output_csv,
)


# --- Earth Search and Sentinel-2 settings ---

EARTH_SEARCH_URL = "https://earth-search.aws.element84.com/v1/search"
EARTH_SEARCH_COLLECTION = "sentinel-2-c1-l2a"
REQUEST_TIMEOUT_SECONDS = 120
SEARCH_PAGE_SIZE = 100
BEST_RESOLUTION_METERS = 10
LOW_RESOLUTION_METERS = 60
MAX_WINDOW_OUTPUT_PIXELS = 2500
VALID_SCL_VALUES = (4, 5, 6, 7)


# --- Local cache model ---

@dataclass(frozen=True)
class RasterTile:
    # Local windows are tiled so cached scene rasters stay reasonably small.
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


@dataclass(frozen=True)
class SceneWindow:
    item_id: str
    tile: RasterTile
    path: Path


class Sentinel2AwsNdviClient(RemoteSensorClient):
    # --- Client metadata and main workflow ---

    source_id = "sentinel2_aws_ndvi"
    variable = "ndvi"
    unit = "index"
    filename_variable = "ndvi"
    filename_source = "sentinel2aws"
    supported_frequencies = {"monthly"}
    supported_resolutions = {"best": "10m", "low": "60m"}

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
        session = requests.Session()
        tiles = self.raster_tiles(aoi_features, request.resolution)
        print(f"Earth Search raster tiles: {len(tiles)}")

        all_rows = []
        periods = iter_periods(request.years, request.frequency)
        for index, (period_start, period_end) in enumerate(periods, start=1):
            period_label = period_label_for_frequency(request.frequency, period_start)
            try:
                scenes = retry_request(
                    lambda: self.search_scenes(session, request, aoi_features, period_start, period_end)
                )
            except requests.RequestException as error:
                if not is_transient_request_error(error):
                    raise
                print(f"Earth Search warning: {period_label} catalogue search failed after retry: {error}")
                scenes = []
            scene_windows, cached_count, requested_count, skipped_count = (
                self.cached_or_create_scene_windows(
                    request,
                    output_dir,
                    scenes,
                    tiles,
                )
            )
            rows = self.rows_from_scene_windows(
                request,
                aoi_features,
                period_start,
                scene_windows,
            )
            all_rows.extend(rows)

            cache_status = (
                f"{len(scenes)} scene(s), cached={cached_count}, "
                f"requested={requested_count}"
            )
            if skipped_count:
                cache_status += f", skipped={skipped_count}"
            print(f"[{index}/{len(periods)}] {period_label}: ok ({cache_status})")

        write_standard_output_csv(output_path, all_rows)
        print(f"Done. Wrote {len(all_rows)} row(s): {output_path}")
        return [output_path]

    # --- STAC search ---

    def search_scenes(
        self,
        session: requests.Session,
        request: DownloadRequest,
        aoi_features: list[AoiFeature],
        period_start: str,
        period_end: str,
    ) -> list[dict[str, Any]]:
        max_cloud_cover = float(request.source_options.get("max_cloud_cover", 100))
        payload = {
            "collections": [EARTH_SEARCH_COLLECTION],
            "bbox": list(self.bounding_box(aoi_features)),
            "datetime": f"{period_start}T00:00:00Z/{period_end}T23:59:59Z",
            "limit": SEARCH_PAGE_SIZE,
        }
        features = self.search_all_pages(session, payload)
        scenes = [
            feature
            for feature in features
            if self.scene_has_assets(feature)
            and self.cloud_cover(feature) <= max_cloud_cover
        ]
        return sorted(
            scenes,
            key=lambda scene: (
                scene.get("properties", {}).get("datetime", ""),
                scene.get("id", ""),
            ),
        )

    def search_all_pages(
        self,
        session: requests.Session,
        payload: dict[str, Any],
    ) -> list[dict[str, Any]]:
        url = EARTH_SEARCH_URL
        method = "POST"
        body = payload
        features = []
        while True:
            if method == "POST":
                response = session.post(url, json=body, timeout=REQUEST_TIMEOUT_SECONDS)
            else:
                response = session.get(url, timeout=REQUEST_TIMEOUT_SECONDS)
            response.raise_for_status()
            data = response.json()
            features.extend(data.get("features", []))

            next_link = self.next_link(data)
            if next_link is None:
                break

            url = next_link["href"]
            method = next_link.get("method", "GET").upper()
            body = next_link.get("body", {})
        return features

    def next_link(self, data: dict[str, Any]) -> dict[str, Any] | None:
        for link in data.get("links", []):
            if link.get("rel") == "next" and link.get("href"):
                return link
        return None

    def scene_has_assets(self, scene: dict[str, Any]) -> bool:
        assets = scene.get("assets", {})
        return all(asset_key in assets for asset_key in ("red", "nir", "scl"))

    def cloud_cover(self, scene: dict[str, Any]) -> float:
        value = scene.get("properties", {}).get("eo:cloud_cover", 100)
        try:
            return float(value)
        except (TypeError, ValueError):
            return 100.0

    def bounding_box(self, aoi_features: list[AoiFeature]) -> tuple[float, float, float, float]:
        geometry = unary_union(
            [make_valid(wkt.loads(feature.geometry_wkt)) for feature in aoi_features]
        )
        return geometry.bounds

    # --- Scene-window cache handling ---

    def cached_or_create_scene_windows(
        self,
        request: DownloadRequest,
        output_dir: Path,
        scenes: list[dict[str, Any]],
        tiles: list[RasterTile],
    ) -> tuple[list[SceneWindow], int, int, int]:
        scene_windows = []
        cached_count = 0
        requested_count = 0
        skipped_count = 0
        for scene in scenes:
            for tile in self.scene_tiles(scene, tiles):
                cache_path = self.build_cache_path(
                    output_dir,
                    self.scene_window_cache_filename(request, scene, tile),
                )
                if request.cache and self.raster_is_readable(cache_path):
                    cached_count += 1
                    scene_windows.append(SceneWindow(scene["id"], tile, cache_path))
                    continue

                try:
                    self.create_scene_ndvi_window(request, scene, tile, cache_path)
                except (
                    OSError,
                    RuntimeError,
                    requests.RequestException,
                    rasterio.errors.RasterioError,
                ) as error:
                    skipped_count += 1
                    print(
                        f"Earth Search warning: skipped {scene.get('id', '<unknown>')} "
                        f"{tile.id}: {error}"
                    )
                    continue

                requested_count += 1
                scene_windows.append(SceneWindow(scene["id"], tile, cache_path))

        return scene_windows, cached_count, requested_count, skipped_count

    def scene_tiles(
        self,
        scene: dict[str, Any],
        tiles: list[RasterTile],
    ) -> list[RasterTile]:
        scene_bbox = scene.get("bbox")
        if not scene_bbox:
            return tiles

        scene_geometry = box(*scene_bbox)
        return [
            tile
            for tile in tiles
            if scene_geometry.intersects(tile.geometry)
        ]

    def create_scene_ndvi_window(
        self,
        request: DownloadRequest,
        scene: dict[str, Any],
        tile: RasterTile,
        cache_path: Path,
    ) -> None:
        assets = scene["assets"]
        red_asset = assets["red"]
        nir_asset = assets["nir"]
        scl_asset = assets["scl"]

        cache_path.parent.mkdir(parents=True, exist_ok=True)
        temporary_path = cache_path.with_suffix(cache_path.suffix + ".part")
        with self.rasterio_http_env():
            with rasterio.open(self.asset_href(red_asset)) as red_dataset:
                red_window = self.source_window(red_dataset, tile.bounds)
                out_height, out_width = self.output_shape(red_window, red_dataset, request.resolution)
                red = red_dataset.read(
                    1,
                    window=red_window,
                    out_shape=(out_height, out_width),
                    masked=True,
                    resampling=Resampling.average,
                )
                output_transform = self.output_transform(red_dataset, red_window, out_width, out_height)
                output_crs = red_dataset.crs
                red_bounds = window_bounds(red_window, red_dataset.transform)

            with rasterio.open(self.asset_href(nir_asset)) as nir_dataset:
                nir_window = self.source_window_from_source_bounds(nir_dataset, red_bounds)
                nir = nir_dataset.read(
                    1,
                    window=nir_window,
                    out_shape=(out_height, out_width),
                    masked=True,
                    resampling=Resampling.average,
                )

            with rasterio.open(self.asset_href(scl_asset)) as scl_dataset:
                scl_window = self.source_window_from_source_bounds(scl_dataset, red_bounds)
                scl = scl_dataset.read(
                    1,
                    window=scl_window,
                    out_shape=(out_height, out_width),
                    masked=True,
                    resampling=Resampling.nearest,
                )

        ndvi = self.masked_ndvi(red, nir, scl, red_asset, nir_asset)
        profile = {
            "driver": "GTiff",
            "height": ndvi.shape[0],
            "width": ndvi.shape[1],
            "count": 1,
            "dtype": "float32",
            "crs": output_crs,
            "transform": output_transform,
            "nodata": np.nan,
            "compress": "lzw",
        }
        with rasterio.open(temporary_path, "w", **profile) as output:
            output.write(ndvi.filled(np.nan).astype("float32"), 1)

        if not self.raster_is_readable(temporary_path):
            temporary_path.unlink(missing_ok=True)
            raise RuntimeError("cached NDVI scene window is not readable")
        temporary_path.replace(cache_path)

    def rasterio_http_env(self):
        return rasterio.Env(
            GDAL_DISABLE_READDIR_ON_OPEN="EMPTY_DIR",
            GDAL_HTTP_MAX_RETRY=1,
            CPL_VSIL_CURL_ALLOWED_EXTENSIONS=".tif,.TIF,.tiff,.TIFF",
        )

    def asset_href(self, asset: dict[str, Any]) -> str:
        href = asset["href"]
        if href.startswith("s3://"):
            bucket_and_key = href.removeprefix("s3://")
            bucket, key = bucket_and_key.split("/", 1)
            return f"https://{bucket}.s3.us-west-2.amazonaws.com/{key}"
        return href

    def source_window(
        self,
        dataset: rasterio.io.DatasetReader,
        bounds: tuple[float, float, float, float],
    ) -> Window:
        source_bounds = transform_bounds(
            "EPSG:4326",
            dataset.crs,
            *bounds,
            densify_pts=21,
        )
        return self.source_window_from_source_bounds(dataset, source_bounds)

    def source_window_from_source_bounds(
        self,
        dataset: rasterio.io.DatasetReader,
        bounds: tuple[float, float, float, float],
    ) -> Window:
        window = from_bounds(*bounds, transform=dataset.transform)
        window = window.round_offsets().round_lengths()
        full_window = Window(0, 0, dataset.width, dataset.height)
        try:
            clipped = window.intersection(full_window)
        except rasterio.errors.WindowError as error:
            raise RuntimeError("requested tile does not overlap scene asset") from error
        if clipped.width <= 0 or clipped.height <= 0:
            raise RuntimeError("requested tile does not overlap scene asset")
        return clipped

    def output_shape(
        self,
        window: Window,
        dataset: rasterio.io.DatasetReader,
        resolution: str,
    ) -> tuple[int, int]:
        source_resolution = max(abs(dataset.transform.a), abs(dataset.transform.e), 1)
        scale = max(1, self.resolution_meters(resolution) / source_resolution)
        out_width = max(1, math.ceil(window.width / scale))
        out_height = max(1, math.ceil(window.height / scale))
        return out_height, out_width

    def output_transform(
        self,
        dataset: rasterio.io.DatasetReader,
        window: Window,
        out_width: int,
        out_height: int,
    ):
        scale_x = window.width / out_width
        scale_y = window.height / out_height
        return dataset.window_transform(window) * rasterio.Affine.scale(scale_x, scale_y)

    def masked_ndvi(
        self,
        red,
        nir,
        scl,
        red_asset: dict[str, Any],
        nir_asset: dict[str, Any],
    ) -> np.ma.MaskedArray:
        red_values = self.scale_reflectance(red, red_asset)
        nir_values = self.scale_reflectance(nir, nir_asset)
        scl_values = np.ma.asarray(scl)
        valid_scl = np.isin(scl_values.filled(0), VALID_SCL_VALUES)
        valid_scl &= ~np.ma.getmaskarray(scl_values)

        denominator = nir_values + red_values
        ndvi = (nir_values - red_values) / denominator
        invalid = (
            ~valid_scl
            | np.ma.getmaskarray(red_values)
            | np.ma.getmaskarray(nir_values)
            | np.isclose(denominator.filled(0), 0)
        )
        ndvi = np.ma.masked_where(invalid, ndvi)
        ndvi = np.ma.masked_invalid(ndvi)
        ndvi = np.ma.masked_outside(ndvi, -1.0, 1.0)
        return ndvi.astype("float32")

    def scale_reflectance(self, values, asset: dict[str, Any]) -> np.ma.MaskedArray:
        scale, offset = self.asset_scale_offset(asset)
        data = np.ma.asarray(values).astype("float32")
        return data * scale + offset

    def asset_scale_offset(self, asset: dict[str, Any]) -> tuple[float, float]:
        raster_bands = asset.get("raster:bands") or []
        if raster_bands:
            band = raster_bands[0]
            return float(band.get("scale", 1.0)), float(band.get("offset", 0.0))
        return 1.0, 0.0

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

    def rows_from_scene_windows(
        self,
        request: DownloadRequest,
        aoi_features: list[AoiFeature],
        period_start: str,
        scene_windows: list[SceneWindow],
    ) -> list[dict[str, Any]]:
        rows = []
        source_item_id = self.source_item_id(scene_windows)
        for feature in aoi_features:
            value = self.median_value(scene_windows, feature.geometry_wkt)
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
        return rows

    def source_item_id(self, scene_windows: list[SceneWindow]) -> str | None:
        item_ids = sorted({scene_window.item_id for scene_window in scene_windows})
        if not item_ids:
            return None
        return ";".join(item_ids)

    # --- Geometry-to-raster extraction ---

    def median_value(
        self,
        scene_windows: list[SceneWindow],
        geometry_wkt: str,
    ) -> float | None:
        geometry = make_valid(wkt.loads(geometry_wkt))
        if geometry.is_empty:
            return None
        if self.is_point_geometry(geometry):
            return self.median_point_value(scene_windows, geometry)

        values = []
        for scene_window in scene_windows:
            if not geometry.intersects(scene_window.tile.geometry):
                continue
            try:
                with rasterio.open(scene_window.path) as dataset:
                    source_geometry = transform_geom(
                        "EPSG:4326",
                        dataset.crs,
                        geometry.__geo_interface__,
                    )
                    masked_values, _ = mask(
                        dataset,
                        [source_geometry],
                        crop=True,
                        filled=False,
                        all_touched=True,
                    )
            except (OSError, ValueError, rasterio.errors.RasterioError):
                continue

            valid_values = self.valid_ndvi_values(masked_values[0])
            if valid_values.size:
                values.append(valid_values)

        if not values:
            return None
        return float(np.median(np.concatenate(values)))

    def median_point_value(
        self,
        scene_windows: list[SceneWindow],
        geometry,
    ) -> float | None:
        values = []
        points = self.point_geometries(geometry)
        for scene_window in scene_windows:
            tile_points = [
                point
                for point in points
                if scene_window.tile.geometry.covers(point)
            ]
            if not tile_points:
                continue

            try:
                with rasterio.open(scene_window.path) as dataset:
                    coordinates = self.transformed_point_coordinates(dataset, tile_points)
                    samples = list(dataset.sample(coordinates, masked=True))
            except (OSError, rasterio.errors.RasterioError):
                continue

            for sample in samples:
                value = sample[0]
                if np.ma.is_masked(value) or not np.isfinite(value):
                    continue
                values.append(float(value))

        if not values:
            return None
        return float(np.median(np.array(values, dtype="float32")))

    def valid_ndvi_values(self, values) -> np.ndarray:
        data = np.ma.asarray(values)
        valid_values = data.compressed().astype("float32")
        valid_values = valid_values[np.isfinite(valid_values)]
        valid_values = valid_values[(valid_values >= -1.0) & (valid_values <= 1.0)]
        return valid_values

    def is_point_geometry(self, geometry) -> bool:
        return geometry.geom_type in {"Point", "MultiPoint"}

    def point_geometries(self, geometry) -> list[Any]:
        if geometry.geom_type == "Point":
            return [geometry]
        return [point for point in geometry.geoms if not point.is_empty]

    def transformed_point_coordinates(
        self,
        dataset: rasterio.io.DatasetReader,
        points: list[Any],
    ) -> list[tuple[float, float]]:
        coordinates = [(point.x, point.y) for point in points]
        if dataset.crs is None or str(dataset.crs).upper() in {"EPSG:4326", "OGC:CRS84"}:
            return coordinates

        xs, ys = transform(
            "EPSG:4326",
            dataset.crs,
            [coordinate[0] for coordinate in coordinates],
            [coordinate[1] for coordinate in coordinates],
        )
        return list(zip(xs, ys))

    # --- Spatial tiling ---

    def raster_tiles(
        self,
        aoi_features: list[AoiFeature],
        resolution: str,
    ) -> list[RasterTile]:
        geometry = self.union_geometry(aoi_features)
        full_width, full_height = self.output_size(geometry.bounds, resolution)
        total_columns = max(1, math.ceil(full_width / MAX_WINDOW_OUTPUT_PIXELS))
        total_rows = max(1, math.ceil(full_height / MAX_WINDOW_OUTPUT_PIXELS))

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

    def scene_window_cache_filename(
        self,
        request: DownloadRequest,
        scene: dict[str, Any],
        tile: RasterTile,
    ) -> str:
        tile_signature = self.tile_cache_signature(tile, request.resolution)
        item_id = self.safe_filename(scene["id"])
        return (
            f"ndvi_sentinel2aws_{request.resolution}_{item_id}_"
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

    def safe_filename(self, value: str) -> str:
        return re.sub(r"[^A-Za-z0-9_.-]+", "_", value)
