### Landsat NDVI client using official USGS M2M Collection 2 Level-2 bundles
### AS 🐚🫧🪼🪸
### 08.12.2026 (Last update)

import os
import re
import tarfile
import time
from dataclasses import dataclass
from datetime import date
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


# --- USGS M2M and Landsat settings ---

M2M_BASE_URL = "https://m2m.cr.usgs.gov/api/api/json/stable"
REQUEST_TIMEOUT_SECONDS = 300
SCENE_SEARCH_PAGE_SIZE = 500
DOWNLOAD_RETRIEVE_MAX_ATTEMPTS = 20
DOWNLOAD_RETRIEVE_SLEEP_SECONDS = 30
SURFACE_REFLECTANCE_SCALE = 0.0000275
SURFACE_REFLECTANCE_OFFSET = -0.2
LANDSAT_NDVI_VALID_MIN = -1.0
LANDSAT_NDVI_VALID_MAX = 1.0

LANDSAT_DATASETS = {
    "landsat_tm_c2_l2": {
        "name": "Landsat 4-5 TM C2 L2",
        "red_band": "SR_B3",
        "nir_band": "SR_B4",
    },
    "landsat_etm_c2_l2": {
        "name": "Landsat 7 ETM+ C2 L2",
        "red_band": "SR_B3",
        "nir_band": "SR_B4",
    },
    "landsat_ot_c2_l2": {
        "name": "Landsat 8-9 OLI/TIRS C2 L2",
        "red_band": "SR_B4",
        "nir_band": "SR_B5",
    },
}


# --- Scene models ---

@dataclass(frozen=True)
class LandsatScene:
    dataset_name: str
    entity_id: str
    display_id: str
    acquisition_date: date
    cloud_cover: float | None


@dataclass(frozen=True)
class LandsatSceneAssets:
    scene: LandsatScene
    red_path: Path
    nir_path: Path
    qa_path: Path


class LandsatNdviClient(RemoteSensorClient):
    # --- Client metadata and main workflow ---

    source_id = "landsat_ndvi"
    variable = "ndvi"
    unit = "index"
    filename_variable = "ndvi"
    filename_source = "landsat"
    supported_frequencies = {"monthly", "yearly"}
    supported_resolutions = {"best": "30m", "low": "30m"}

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

        session = self.authenticated_session()
        self.require_download_permissions(session)

        scenes = self.search_all_scenes(session, request, aoi_features)
        print(f"USGS Landsat scenes: {len(scenes)}")
        assets, cached_count, requested_count = self.cached_or_download_assets(
            request,
            output_dir,
            session,
            scenes,
        )
        print(
            "USGS Landsat assets: "
            f"{len(assets)} scene(s) (cached={cached_count}, requested={requested_count})"
        )

        output_path = self.build_output_path(request, output_dir)
        all_rows = []
        periods = iter_periods(request.years, request.frequency)
        for index, (period_start, period_end) in enumerate(periods, start=1):
            period_assets = self.assets_for_period(assets, period_start, period_end)
            rows = self.rows_from_assets(
                request,
                aoi_features,
                period_start,
                period_assets,
            )
            all_rows.extend(rows)
            period_label = period_label_for_frequency(request.frequency, period_start)
            print(f"[{index}/{len(periods)}] {period_label}: {len(period_assets)} scene(s)")

        write_standard_output_csv(output_path, all_rows)
        print(f"Done. Wrote {len(all_rows)} row(s): {output_path}")
        return [output_path]

    # --- Credentials and M2M requests ---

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

    def authenticated_session(self) -> requests.Session:
        username = os.environ.get("USGS_USERNAME")
        token = os.environ.get("USGS_M2M_TOKEN")
        if not username or not token:
            raise EnvironmentError(
                "USGS credentials are missing. Set USGS_USERNAME and "
                "USGS_M2M_TOKEN in your environment or in a local .env file."
            )

        print("USGS M2M authentication: starting")
        session = requests.Session()
        api_key = self.m2m_request(
            session,
            "login-token",
            {
                "username": username,
                "token": token,
            },
            authenticated=False,
        )
        session.headers.update({"X-Auth-Token": api_key})
        print("USGS M2M authentication: ok")
        return session

    def require_download_permissions(self, session: requests.Session) -> None:
        permissions = self.m2m_request(session, "permissions", {})
        print(f"USGS M2M permissions: {', '.join(permissions)}")
        if "download" not in permissions and "order" not in permissions:
            raise PermissionError(
                "Your USGS M2M token is valid, but it does not have download/order "
                "permission yet. Request MACHINE access in the USGS ERS profile "
                "access page, then retry after approval."
            )

    def m2m_request(
        self,
        session: requests.Session,
        endpoint: str,
        payload: dict[str, Any],
        *,
        authenticated: bool = True,
    ) -> Any:
        headers = None if authenticated else {"X-Auth-Token": ""}
        response = session.post(
            f"{M2M_BASE_URL}/{endpoint}",
            json=payload,
            headers=headers,
            timeout=REQUEST_TIMEOUT_SECONDS,
        )
        if response.status_code == 403:
            raise PermissionError(
                f"USGS M2M endpoint '{endpoint}' returned HTTP 403. "
                "Check that MACHINE access is approved for this account."
            )
        response.raise_for_status()

        result = response.json()
        if result.get("errorCode"):
            raise RuntimeError(
                f"USGS M2M endpoint '{endpoint}' failed: "
                f"{result.get('errorCode')} - {result.get('errorMessage')}"
            )
        return result.get("data")

    # --- Scene search ---

    def search_all_scenes(
        self,
        session: requests.Session,
        request: DownloadRequest,
        aoi_features: list[AoiFeature],
    ) -> list[LandsatScene]:
        scenes = []
        search_error = None
        for dataset_name in LANDSAT_DATASETS:
            try:
                scenes.extend(retry_request(
                    lambda: self.search_dataset_scenes(session, request, aoi_features, dataset_name)
                ))
            except requests.RequestException as error:
                if not is_transient_request_error(error):
                    raise
                search_error = error
                print(
                    f"Landsat warning: {dataset_name} search failed after retry "
                    f"for {request.years[0]} through {request.years[-1]}: {error}"
                )
        if not scenes and search_error is not None:
            raise search_error
        return sorted(scenes, key=lambda scene: (scene.acquisition_date, scene.display_id))

    def search_dataset_scenes(
        self,
        session: requests.Session,
        request: DownloadRequest,
        aoi_features: list[AoiFeature],
        dataset_name: str,
    ) -> list[LandsatScene]:
        bounds = self.bounding_box(aoi_features)
        start = date(request.years[0], 1, 1).isoformat()
        end = date(request.years[-1], 12, 31).isoformat()
        scenes = []
        starting_number = 1
        page_number = 1

        while True:
            print(
                f"USGS scene search: {dataset_name}, page {page_number}, "
                f"starting record {starting_number}",
                flush=True,
            )
            payload = {
                "datasetName": dataset_name,
                "maxResults": SCENE_SEARCH_PAGE_SIZE,
                "startingNumber": starting_number,
                "sceneFilter": {
                    "acquisitionFilter": {
                        "start": start,
                        "end": end,
                    },
                    "spatialFilter": self.spatial_filter(bounds),
                    "cloudCoverFilter": {
                        "min": 0,
                        "max": 100,
                    },
                },
            }
            data = self.m2m_request(session, "scene-search", payload)
            results = data.get("results", [])
            print(
                f"USGS scene search: {dataset_name}, page {page_number}: "
                f"{len(results)} result(s)",
                flush=True,
            )
            for result in results:
                scene = self.scene_from_result(dataset_name, result)
                if scene is not None:
                    scenes.append(scene)

            next_record = data.get("nextRecord")
            # M2M can return the final record number as nextRecord, then return
            # that same record and cursor forever. A short page is complete, and
            # a cursor that does not advance must never be followed.
            if (
                not next_record
                or len(results) < SCENE_SEARCH_PAGE_SIZE
                or next_record <= starting_number
            ):
                break
            starting_number = next_record
            page_number += 1

        return scenes

    def scene_from_result(
        self,
        dataset_name: str,
        result: dict[str, Any],
    ) -> LandsatScene | None:
        display_id = result.get("displayId") or self.metadata_value(result, "ID")
        entity_id = result.get("entityId")
        acquisition_date = self.scene_date(display_id)
        if not display_id or not entity_id or acquisition_date is None:
            return None
        return LandsatScene(
            dataset_name=dataset_name,
            entity_id=entity_id,
            display_id=display_id,
            acquisition_date=acquisition_date,
            cloud_cover=self.float_or_none(result.get("cloudCover")),
        )

    def bounding_box(self, aoi_features: list[AoiFeature]) -> tuple[float, float, float, float]:
        geometry = unary_union(
            [make_valid(wkt.loads(feature.geometry_wkt)) for feature in aoi_features]
        )
        return geometry.bounds

    def spatial_filter(
        self,
        bounds: tuple[float, float, float, float],
    ) -> dict[str, Any]:
        min_lon, min_lat, max_lon, max_lat = bounds
        return {
            "filterType": "mbr",
            "lowerLeft": {
                "latitude": min_lat,
                "longitude": min_lon,
            },
            "upperRight": {
                "latitude": max_lat,
                "longitude": max_lon,
            },
        }

    # --- Bundle download and cache handling ---

    def cached_or_download_assets(
        self,
        request: DownloadRequest,
        output_dir: Path,
        session: requests.Session,
        scenes: list[LandsatScene],
    ) -> tuple[list[LandsatSceneAssets], int, int]:
        cached_count = 0
        requested_count = 0
        assets = []
        scenes_needing_download = []

        for scene in scenes:
            cached_assets = self.cached_scene_assets(scene, output_dir) if request.cache else None
            if request.cache and cached_assets is None:
                cache_path = self.bundle_cache_path(output_dir, scene)
                if self.bundle_is_usable(cache_path):
                    cached_assets = self.extract_usable_scene_assets(scene, output_dir, cache_path)
            if cached_assets is not None:
                cached_count += 1
                assets.append(cached_assets)
            else:
                scenes_needing_download.append(scene)

        downloads_by_scene = self.download_options_by_scene(session, scenes_needing_download)
        for scene in scenes_needing_download:
            cache_path = self.bundle_cache_path(output_dir, scene)
            download_url = downloads_by_scene.get(scene.entity_id)
            if download_url is None:
                continue
            try:
                retry_request(lambda: self.download_bundle(session, download_url, cache_path))
            except requests.HTTPError as error:
                if not is_transient_request_error(error) and (
                    error.response is None or error.response.status_code not in {404, 410}
                ):
                    raise
                print(f"Landsat warning: skipped {scene.display_id}: {error}")
                continue
            except (OSError, RuntimeError, requests.RequestException) as error:
                print(f"Landsat warning: skipped {scene.display_id}: {error}")
                continue
            requested_count += 1

            scene_assets = self.extract_usable_scene_assets(scene, output_dir, cache_path)
            if scene_assets is not None:
                assets.append(scene_assets)

        return assets, cached_count, requested_count

    def extract_usable_scene_assets(
        self, scene: LandsatScene, output_dir: Path, cache_path: Path
    ) -> LandsatSceneAssets | None:
        try:
            return self.extract_scene_assets(scene, output_dir, cache_path)
        except (OSError, RuntimeError, tarfile.TarError) as error:
            print(f"Landsat warning: skipped {scene.display_id}: {error}")
            return None

    def download_options_by_scene(
        self,
        session: requests.Session,
        scenes: list[LandsatScene],
    ) -> dict[str, str]:
        downloads_by_scene = {}
        scenes_by_dataset = self.group_scenes_by_dataset(scenes)
        for dataset_name, dataset_scenes in scenes_by_dataset.items():
            entity_ids = [scene.entity_id for scene in dataset_scenes]
            if not entity_ids:
                continue

            try:
                products = retry_request(lambda: self.m2m_request(
                    session, "download-options", {"datasetName": dataset_name, "entityIds": entity_ids}
                ))
            except requests.RequestException as error:
                if not is_transient_request_error(error):
                    raise
                print(f"Landsat warning: {dataset_name} download options failed after retry: {error}")
                continue
            downloads = [
                {
                    "entityId": product["entityId"],
                    "productId": product["id"],
                }
                for product in products
                if product.get("available") and self.is_level2_bundle(product)
            ]
            if not downloads:
                continue

            label = f"remote-sensor-landsat-{dataset_name}-{int(time.time())}"
            try:
                request_data = self.m2m_request(
                    session, "download-request", {"downloads": downloads, "label": label}
                )
            except requests.RequestException as error:
                if not is_transient_request_error(error):
                    raise
                print(f"Landsat warning: {dataset_name} order response failed; checking {label}: {error}")
                request_data = {}
            dataset_downloads_by_scene = self.available_downloads(request_data)
            expected_count = len(downloads)
            attempts = 0
            while len(dataset_downloads_by_scene) < expected_count:
                try:
                    retrieve_data = retry_request(lambda: self.m2m_request(
                        session, "download-retrieve", {"label": label}
                    ))
                except requests.RequestException as error:
                    if not is_transient_request_error(error):
                        raise
                    print(f"Landsat warning: {dataset_name} order retrieval failed after retry: {error}")
                    break
                if retrieve_data is None:
                    break
                dataset_downloads_by_scene.update(self.available_downloads(retrieve_data))
                if len(dataset_downloads_by_scene) >= expected_count:
                    break
                if not self.has_pending_downloads(retrieve_data):
                    break
                attempts += 1
                if attempts >= DOWNLOAD_RETRIEVE_MAX_ATTEMPTS:
                    break
                time.sleep(DOWNLOAD_RETRIEVE_SLEEP_SECONDS)
            downloads_by_scene.update(dataset_downloads_by_scene)

        return downloads_by_scene

    def available_downloads(self, data: dict[str, Any]) -> dict[str, str]:
        downloads = {}
        for key in ("availableDownloads", "available", "requestedDownloads", "requested"):
            for item in data.get(key) or []:
                url = item.get("url")
                entity_id = item.get("entityId")
                if url and entity_id:
                    downloads[entity_id] = url
        return downloads

    def has_pending_downloads(self, data: dict[str, Any]) -> bool:
        return bool(data.get("preparingDownloads") or data.get("preparing"))

    def is_level2_bundle(self, product: dict[str, Any]) -> bool:
        product_name = product.get("productName", "").lower()
        return "level-2" in product_name and "bundle" in product_name

    def download_bundle(
        self,
        session: requests.Session,
        url: str,
        cache_path: Path,
    ) -> None:
        response = session.get(
            url,
            allow_redirects=True,
            stream=True,
            timeout=REQUEST_TIMEOUT_SECONDS,
        )
        response.raise_for_status()
        content_type = response.headers.get("Content-Type", "").lower()
        if "html" in content_type:
            raise RuntimeError(
                "USGS returned an HTML page instead of a Landsat bundle. "
                "Check the M2M token and download permissions."
            )

        cache_path.parent.mkdir(parents=True, exist_ok=True)
        temporary_path = cache_path.with_suffix(cache_path.suffix + ".part")
        with temporary_path.open("wb") as file:
            for chunk in response.iter_content(chunk_size=1024 * 1024):
                if chunk:
                    file.write(chunk)
        temporary_path.replace(cache_path)
        if not self.bundle_is_usable(cache_path):
            raise RuntimeError(f"Landsat bundle is not a readable tar archive: {cache_path}")

    def cached_scene_assets(
        self,
        scene: LandsatScene,
        output_dir: Path,
    ) -> LandsatSceneAssets | None:
        paths = self.required_band_paths(scene, output_dir)
        if all(self.raster_is_readable(path) for path in paths.values()):
            return LandsatSceneAssets(
                scene=scene,
                red_path=paths["red"],
                nir_path=paths["nir"],
                qa_path=paths["qa"],
            )
        return None

    def extract_scene_assets(
        self,
        scene: LandsatScene,
        output_dir: Path,
        bundle_path: Path,
    ) -> LandsatSceneAssets | None:
        paths = self.required_band_paths(scene, output_dir)
        if all(self.raster_is_readable(path) for path in paths.values()):
            return LandsatSceneAssets(
                scene=scene,
                red_path=paths["red"],
                nir_path=paths["nir"],
                qa_path=paths["qa"],
            )

        if not tarfile.is_tarfile(bundle_path):
            raise RuntimeError(f"Landsat bundle is not a tar archive: {bundle_path}")

        with tarfile.open(bundle_path, "r:*") as archive:
            members_by_band = self.required_members_by_band(scene, archive)
            if set(members_by_band) != {"red", "nir", "qa"}:
                return None

            for band_role, member in members_by_band.items():
                target_path = paths[band_role]
                if self.raster_is_readable(target_path):
                    continue
                source = archive.extractfile(member)
                if source is None:
                    continue
                target_path.parent.mkdir(parents=True, exist_ok=True)
                with target_path.open("wb") as target:
                    target.write(source.read())

        if all(self.raster_is_readable(path) for path in paths.values()):
            return LandsatSceneAssets(
                scene=scene,
                red_path=paths["red"],
                nir_path=paths["nir"],
                qa_path=paths["qa"],
            )
        return None

    def bundle_is_usable(self, bundle_path: Path) -> bool:
        return (
            bundle_path.exists()
            and bundle_path.stat().st_size > 0
            and tarfile.is_tarfile(bundle_path)
        )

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

    def required_members_by_band(
        self,
        scene: LandsatScene,
        archive: tarfile.TarFile,
    ) -> dict[str, tarfile.TarInfo]:
        bands = self.required_band_names(scene)
        members_by_band = {}
        for member in archive.getmembers():
            if not member.isfile():
                continue
            name = Path(member.name).name.upper()
            for band_role, band_name in bands.items():
                if name.endswith(f"_{band_name}.TIF"):
                    members_by_band[band_role] = member
        return members_by_band

    # --- CSV row extraction ---

    def rows_from_assets(
        self,
        request: DownloadRequest,
        aoi_features: list[AoiFeature],
        period_start: str,
        assets: list[LandsatSceneAssets],
    ) -> list[dict[str, Any]]:
        rows = []
        source_item_id = ";".join(asset.scene.display_id for asset in assets) or None
        for feature in aoi_features:
            value = self.median_value(assets, feature.geometry_wkt)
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
        assets: list[LandsatSceneAssets],
        geometry_wkt: str,
    ) -> float | None:
        geometry = make_valid(wkt.loads(geometry_wkt))
        if geometry.is_empty:
            return None

        values = []
        for asset in assets:
            scene_values = self.scene_ndvi_values(asset, geometry)
            if scene_values.size:
                values.append(scene_values)

        if not values:
            return None
        return float(np.median(np.concatenate(values)))

    def scene_ndvi_values(
        self,
        asset: LandsatSceneAssets,
        geometry,
    ) -> np.ndarray:
        if self.is_point_geometry(geometry):
            return self.scene_point_ndvi_values(asset, geometry)

        try:
            with rasterio.open(asset.red_path) as red_dataset:
                source_geometry = transform_geom(
                    "EPSG:4326",
                    red_dataset.crs,
                    mapping(geometry),
                )
                red, _ = mask(
                    red_dataset,
                    [source_geometry],
                    crop=True,
                    filled=False,
                    all_touched=True,
                )

            with rasterio.open(asset.nir_path) as nir_dataset:
                nir, _ = mask(
                    nir_dataset,
                    [source_geometry],
                    crop=True,
                    filled=False,
                    all_touched=True,
                )

            with rasterio.open(asset.qa_path) as qa_dataset:
                qa, _ = mask(
                    qa_dataset,
                    [source_geometry],
                    crop=True,
                    filled=False,
                    all_touched=True,
                )
        except (OSError, ValueError, rasterio.errors.RasterioError):
            return np.array([], dtype="float32")

        red_values = self.scale_reflectance(red[0])
        nir_values = self.scale_reflectance(nir[0])
        qa_values = np.ma.asarray(qa[0])
        valid_mask = self.valid_qa_mask(qa_values)
        denominator = np.ma.masked_where((nir_values + red_values) == 0, nir_values + red_values)
        ndvi = (nir_values - red_values) / denominator
        ndvi = np.ma.masked_where(~valid_mask, ndvi)
        ndvi = np.ma.masked_invalid(ndvi)
        ndvi = np.ma.masked_outside(ndvi, LANDSAT_NDVI_VALID_MIN, LANDSAT_NDVI_VALID_MAX)
        return ndvi.compressed().astype("float32")

    def scene_point_ndvi_values(
        self,
        asset: LandsatSceneAssets,
        geometry,
    ) -> np.ndarray:
        points = self.point_geometries(geometry)
        if not points:
            return np.array([], dtype="float32")

        try:
            with rasterio.open(asset.red_path) as red_dataset:
                coordinates = self.transformed_point_coordinates(red_dataset, points)
                red = self.sample_band(red_dataset, coordinates)

            with rasterio.open(asset.nir_path) as nir_dataset:
                nir = self.sample_band(nir_dataset, coordinates)

            with rasterio.open(asset.qa_path) as qa_dataset:
                qa = self.sample_band(qa_dataset, coordinates)
        except (OSError, rasterio.errors.RasterioError):
            return np.array([], dtype="float32")

        red_values = self.scale_reflectance(red)
        nir_values = self.scale_reflectance(nir)
        qa_values = np.ma.asarray(qa)
        valid_mask = self.valid_qa_mask(qa_values)
        denominator = np.ma.masked_where((nir_values + red_values) == 0, nir_values + red_values)
        ndvi = (nir_values - red_values) / denominator
        ndvi = np.ma.masked_where(~valid_mask, ndvi)
        ndvi = np.ma.masked_invalid(ndvi)
        ndvi = np.ma.masked_outside(ndvi, LANDSAT_NDVI_VALID_MIN, LANDSAT_NDVI_VALID_MAX)
        return ndvi.compressed().astype("float32")

    def sample_band(
        self,
        dataset: rasterio.io.DatasetReader,
        coordinates: list[tuple[float, float]],
    ) -> np.ma.MaskedArray:
        values = [sample[0] for sample in dataset.sample(coordinates, masked=True)]
        return np.ma.array(values)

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

    def scale_reflectance(self, values: Any) -> np.ma.MaskedArray:
        data = np.ma.asarray(values).astype("float32")
        return data * SURFACE_REFLECTANCE_SCALE + SURFACE_REFLECTANCE_OFFSET

    def valid_qa_mask(self, qa_values: np.ma.MaskedArray) -> np.ndarray:
        qa = qa_values.filled(0).astype("uint16")
        invalid_bits = [
            0,  # fill
            1,  # dilated cloud
            2,  # cirrus
            3,  # cloud
            4,  # cloud shadow
            5,  # snow
        ]
        mask_values = np.zeros(qa.shape, dtype=bool)
        for bit in invalid_bits:
            mask_values |= (qa & (1 << bit)) != 0
        return ~mask_values & ~np.ma.getmaskarray(qa_values)

    # --- Scene, period, and filename helpers ---

    def assets_for_period(
        self,
        assets: list[LandsatSceneAssets],
        period_start: str,
        period_end: str,
    ) -> list[LandsatSceneAssets]:
        start = parse_iso_date(period_start)
        end = parse_iso_date(period_end)
        return [
            asset
            for asset in assets
            if start <= asset.scene.acquisition_date <= end
        ]

    def required_band_names(self, scene: LandsatScene) -> dict[str, str]:
        dataset = LANDSAT_DATASETS[scene.dataset_name]
        return {
            "red": dataset["red_band"],
            "nir": dataset["nir_band"],
            "qa": "QA_PIXEL",
        }

    def required_band_paths(
        self,
        scene: LandsatScene,
        output_dir: Path,
    ) -> dict[str, Path]:
        return {
            band_role: self.build_cache_path(
                output_dir,
                f"{scene.display_id}_{band_name}.TIF",
            )
            for band_role, band_name in self.required_band_names(scene).items()
        }

    def bundle_cache_path(
        self,
        output_dir: Path,
        scene: LandsatScene,
    ) -> Path:
        return self.build_cache_path(output_dir, f"{scene.display_id}_bundle.tar")

    def group_scenes_by_dataset(
        self,
        scenes: list[LandsatScene],
    ) -> dict[str, list[LandsatScene]]:
        grouped = {dataset_name: [] for dataset_name in LANDSAT_DATASETS}
        for scene in scenes:
            grouped[scene.dataset_name].append(scene)
        return grouped

    def scene_date(self, display_id: str | None) -> date | None:
        if not display_id:
            return None
        match = re.search(r"_L2\w{2}_\d{6}_(\d{8})_", display_id)
        if match is None:
            match = re.search(r"_(\d{8})_", display_id)
        if match is None:
            return None
        return date.fromisoformat(
            f"{match.group(1)[:4]}-{match.group(1)[4:6]}-{match.group(1)[6:]}"
        )

    def metadata_value(
        self,
        result: dict[str, Any],
        field_name: str,
    ) -> str | None:
        for item in result.get("metadata", []):
            if item.get("fieldName") == field_name:
                return item.get("value")
        return None

    def float_or_none(self, value: Any) -> float | None:
        if value is None:
            return None
        try:
            return float(value)
        except (TypeError, ValueError):
            return None
