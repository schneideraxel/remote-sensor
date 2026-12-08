### MODIS NDVI client using NASA Earthdata MOD13Q1 granules
### AS 🐚🫧🪼🪸
### 08.12.2026 (Last update)

import os
import subprocess
from datetime import timedelta
from pathlib import Path
from typing import Any

import numpy as np
import requests
import rasterio
from rasterio.mask import mask
from rasterio.warp import transform, transform_geom
from shapely import wkt
from shapely.geometry import mapping
from shapely.ops import unary_union
from shapely.validation import make_valid

from remote_sensor.aoi import AoiFeature, load_aoi_features, resolve_aoi_path
from remote_sensor.downloader import (
    DownloadRequest,
    RemoteSensorClient,
    iter_periods,
    parse_iso_date,
    is_transient_request_error,
    period_label_for_frequency,
    retry_request,
    standard_output_row,
    write_standard_output_csv,
)


# --- NASA Earthdata and MOD13Q1 settings ---

CMR_GRANULES_URL = "https://cmr.earthdata.nasa.gov/search/granules.umm_json"
REQUEST_TIMEOUT_SECONDS = 300
MODIS_COLLECTION_SHORT_NAME = "MOD13Q1"
MODIS_COLLECTION_VERSION = "061"
MODIS_PERIOD_LOOKBACK_DAYS = 16
MODIS_NDVI_SCALE_FACTOR = 0.0001
MODIS_NDVI_VALID_MIN = -2000
MODIS_NDVI_VALID_MAX = 10000
MODIS_GRID_NAME = "MODIS_Grid_16DAY_250m_500m_VI"
MODIS_NDVI_SUBDATASET = "250m 16 days NDVI"


class ModisNdviClient(RemoteSensorClient):
    # --- Client metadata and main workflow ---

    source_id = "modis_ndvi"
    variable = "ndvi"
    unit = "index"
    filename_variable = "ndvi"
    filename_source = "modis"
    supported_frequencies = {"monthly", "yearly"}
    supported_resolutions = {"best": "250m", "low": "250m"}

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

        session = self.earthdata_session()
        output_path = self.build_output_path(request, output_dir)
        all_rows = []
        periods = iter_periods(request.years, request.frequency)
        for index, (period_start, period_end) in enumerate(periods, start=1):
            period_label = period_label_for_frequency(request.frequency, period_start)
            try:
                granules = retry_request(
                    lambda: self.search_granules(session, aoi_features, period_start, period_end)
                )
            except requests.RequestException as error:
                if not is_transient_request_error(error):
                    raise
                print(f"MODIS warning: {period_label} CMR search failed after retry: {error}")
                granules = []
            granules = self.overlapping_granules(granules, period_start, period_end)
            granule_paths, cached_count, requested_count = self.cached_or_download_granules(
                request,
                output_dir,
                session,
                granules,
            )
            rows = self.rows_from_granules(
                request,
                aoi_features,
                period_start,
                granules,
                granule_paths,
            )
            all_rows.extend(rows)
            print(
                f"[{index}/{len(periods)}] {period_label}: "
                f"{len(granules)} granule(s) "
                f"(cached={cached_count}, requested={requested_count})"
            )

        write_standard_output_csv(output_path, all_rows)
        print(f"Done. Wrote {len(all_rows)} row(s): {output_path}")
        return [output_path]

    # --- Credentials and CMR search ---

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

    def earthdata_session(self) -> requests.Session:
        session = requests.Session()
        token = os.environ.get("EARTHDATA_TOKEN")
        username = os.environ.get("EARTHDATA_USERNAME")
        password = os.environ.get("EARTHDATA_PASSWORD")
        if token:
            session.headers.update({"Authorization": f"Bearer {token}"})
        elif username and password:
            session.auth = (username, password)
        return session

    def search_granules(
        self,
        session: requests.Session,
        aoi_features: list[AoiFeature],
        period_start: str,
        period_end: str,
    ) -> list[dict[str, Any]]:
        start = parse_iso_date(period_start) - timedelta(days=MODIS_PERIOD_LOOKBACK_DAYS)
        end = parse_iso_date(period_end)
        response = session.get(
            CMR_GRANULES_URL,
            params={
                "short_name": MODIS_COLLECTION_SHORT_NAME,
                "version": MODIS_COLLECTION_VERSION,
                "temporal": f"{start.isoformat()}T00:00:00Z,{end.isoformat()}T23:59:59Z",
                "bounding_box": self.bounding_box(aoi_features),
                "downloadable": "true",
                "page_size": 2000,
            },
            timeout=REQUEST_TIMEOUT_SECONDS,
        )
        response.raise_for_status()
        return response.json().get("items", [])

    def overlapping_granules(
        self,
        granules: list[dict[str, Any]],
        period_start: str,
        period_end: str,
    ) -> list[dict[str, Any]]:
        start = parse_iso_date(period_start)
        end = parse_iso_date(period_end)
        overlapping = []
        for granule in granules:
            granule_start, granule_end = self.granule_dates(granule)
            if granule_start <= end and granule_end >= start:
                overlapping.append(granule)
        return overlapping

    def bounding_box(self, aoi_features: list[AoiFeature]) -> str:
        geometry = unary_union(
            [make_valid(wkt.loads(feature.geometry_wkt)) for feature in aoi_features]
        )
        min_lon, min_lat, max_lon, max_lat = geometry.bounds
        return f"{min_lon},{min_lat},{max_lon},{max_lat}"

    # --- Granule download and cache handling ---

    def cached_or_download_granules(
        self,
        request: DownloadRequest,
        output_dir: Path,
        session: requests.Session,
        granules: list[dict[str, Any]],
    ) -> tuple[list[Path], int, int]:
        paths = []
        cached_count = 0
        requested_count = 0
        for granule in granules:
            try:
                url = self.download_url(granule)
            except RuntimeError as error:
                print(f"MODIS warning: skipped granule without download URL: {error}")
                continue

            cache_path = self.build_cache_path(output_dir, self.cache_filename(granule))
            if request.cache and self.cached_granule_is_usable(cache_path):
                cached_count += 1
            else:
                try:
                    retry_request(lambda: self.download_granule(session, url, cache_path))
                except requests.HTTPError as error:
                    if not is_transient_request_error(error) and (
                        error.response is None or error.response.status_code not in {404, 410}
                    ):
                        raise
                    print(f"MODIS warning: skipped {self.granule_id(granule)}: {error}")
                    continue
                except (OSError, RuntimeError, requests.RequestException) as error:
                    print(f"MODIS warning: skipped {self.granule_id(granule)}: {error}")
                    continue
                requested_count += 1
            paths.append(cache_path)
        return paths, cached_count, requested_count

    def download_granule(
        self,
        session: requests.Session,
        url: str,
        cache_path: Path,
    ) -> None:
        response = session.get(
            url,
            allow_redirects=True,
            timeout=REQUEST_TIMEOUT_SECONDS,
        )
        response.raise_for_status()
        content_type = response.headers.get("Content-Type", "").lower()
        if "html" in content_type or response.content.lstrip().startswith(b"<!"):
            raise RuntimeError(
                "MODIS download returned an HTML page instead of an HDF file. "
                "Set EARTHDATA_TOKEN in .env or in your shell environment."
            )
        cache_path.parent.mkdir(parents=True, exist_ok=True)
        cache_path.write_bytes(response.content)
        if cache_path.stat().st_size == 0:
            raise RuntimeError(f"Downloaded empty MODIS granule: {url}")

    def cached_granule_is_usable(self, granule_path: Path) -> bool:
        if not granule_path.exists() or granule_path.stat().st_size == 0:
            return False

        try:
            head = granule_path.read_bytes()[:256].lstrip().lower()
        except OSError:
            return False

        return not (
            head.startswith(b"<!")
            or head.startswith(b"<html")
            or head.startswith(b"{")
        )

    # --- CSV row extraction ---

    def rows_from_granules(
        self,
        request: DownloadRequest,
        aoi_features: list[AoiFeature],
        period_start: str,
        granules: list[dict[str, Any]],
        granule_paths: list[Path],
    ) -> list[dict[str, Any]]:
        rows = []
        source_item_id = ";".join(self.granule_id(granule) for granule in granules) or None
        for feature in aoi_features:
            value = self.median_value(granule_paths, feature.geometry_wkt)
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

    # --- Geometry-to-raster extraction ---

    def median_value(
        self,
        granule_paths: list[Path],
        geometry_wkt: str,
    ) -> float | None:
        geometry = make_valid(wkt.loads(geometry_wkt))
        if geometry.is_empty:
            return None
        if self.is_point_geometry(geometry):
            return self.median_point_value(granule_paths, geometry)

        values = []
        for granule_path in granule_paths:
            try:
                with rasterio.open(self.readable_ndvi_raster(granule_path)) as dataset:
                    source_geometry = transform_geom(
                        "EPSG:4326",
                        dataset.crs,
                        mapping(geometry),
                    )
                    masked_values, _ = mask(
                        dataset,
                        [source_geometry],
                        crop=True,
                        filled=False,
                        all_touched=True,
                    )
            except (OSError, RuntimeError, ValueError, rasterio.errors.RasterioError):
                continue

            valid_values = self.valid_ndvi_values(masked_values[0])
            if valid_values.size:
                values.append(valid_values)

        if not values:
            return None
        return float(np.median(np.concatenate(values)))

    def median_point_value(
        self,
        granule_paths: list[Path],
        geometry,
    ) -> float | None:
        values = []
        points = self.point_geometries(geometry)
        if not points:
            return None

        for granule_path in granule_paths:
            try:
                with rasterio.open(self.readable_ndvi_raster(granule_path)) as dataset:
                    coordinates = self.transformed_point_coordinates(dataset, points)
                    raw_values = [
                        sample[0]
                        for sample in dataset.sample(coordinates, masked=True)
                    ]
            except (OSError, RuntimeError, rasterio.errors.RasterioError):
                continue

            valid_values = self.valid_ndvi_values(np.ma.array(raw_values))
            if valid_values.size:
                values.append(valid_values)

        if not values:
            return None
        return float(np.median(np.concatenate(values)))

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

    def valid_ndvi_values(self, values) -> np.ndarray:
        data = np.ma.asarray(values)
        valid_values = data.compressed().astype("float32")
        valid_values = valid_values[
            (valid_values >= MODIS_NDVI_VALID_MIN)
            & (valid_values <= MODIS_NDVI_VALID_MAX)
        ]
        valid_values = valid_values[np.isfinite(valid_values)]
        return valid_values * MODIS_NDVI_SCALE_FACTOR

    # --- Granule metadata helpers ---

    def readable_ndvi_raster(self, granule_path: Path) -> Path:
        tiff_path = granule_path.with_suffix(".ndvi.tif")
        if self.raster_is_readable(tiff_path):
            return tiff_path

        gdal_translate = self.hdf4_gdal_translate()
        if gdal_translate is None:
            raise RuntimeError(
                "MODIS HDF4 support is missing. Install the local HDF4 GDAL tool "
                "environment with: micromamba create -y -p .micromamba/hdf4 "
                "-c conda-forge gdal libgdal-hdf4"
            )

        subdataset = self.ndvi_subdataset_name(granule_path)
        try:
            subprocess.run(
                [
                    str(gdal_translate),
                    "-overwrite",
                    "-of",
                    "GTiff",
                    subdataset,
                    str(tiff_path),
                ],
                check=True,
                capture_output=True,
                text=True,
            )
        except subprocess.CalledProcessError as error:
            raise RuntimeError(
                f"Could not convert MODIS HDF4 NDVI subdataset: {granule_path}\n"
                f"{error.stderr or error.stdout}"
            ) from error
        if not self.raster_is_readable(tiff_path):
            raise RuntimeError(f"Converted MODIS NDVI raster is not readable: {tiff_path}")
        return tiff_path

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

    def hdf4_gdal_translate(self) -> Path | None:
        project_tool = Path(__file__).resolve().parents[2] / ".micromamba" / "hdf4" / "bin" / "gdal_translate"
        if project_tool.exists():
            return project_tool
        return None

    def ndvi_subdataset_name(self, granule_path: Path) -> str:
        return (
            f'HDF4_EOS:EOS_GRID:"{granule_path}":{MODIS_GRID_NAME}:'
            f'"{MODIS_NDVI_SUBDATASET}"'
        )

    def download_url(self, granule: dict[str, Any]) -> str:
        for related_url in granule.get("umm", {}).get("RelatedUrls", []):
            if related_url.get("Type") == "GET DATA" and related_url.get("URL", "").endswith(".hdf"):
                return related_url["URL"]
        raise RuntimeError(f"Could not find HDF download URL for {self.granule_id(granule)}")

    def granule_id(self, granule: dict[str, Any]) -> str:
        return granule.get("umm", {}).get("GranuleUR") or granule.get("meta", {}).get("native-id", "")

    def granule_dates(self, granule: dict[str, Any]):
        range_date_time = (
            granule.get("umm", {})
            .get("TemporalExtent", {})
            .get("RangeDateTime", {})
        )
        start = range_date_time.get("BeginningDateTime", "")[:10]
        end = range_date_time.get("EndingDateTime", "")[:10] or start
        return parse_iso_date(start), parse_iso_date(end)

    def cache_filename(self, granule: dict[str, Any]) -> str:
        return f"ndvi_modis_{self.granule_id(granule)}.hdf"
