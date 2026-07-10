### AOI file helpers for resolving user-provided region files
### AS 🐚🫧🪼🪸
### 05.04.2026 (Last update)

from pathlib import Path
import csv
import json
import math
from dataclasses import dataclass
from typing import Any


# --- AOI constants and shared feature shape ---

DEFAULT_WKT_COLUMNS = ("wkt", "geometry", "geom")
SUPPORTED_AOI_EXTENSIONS = {".geojson", ".json", ".csv", ".gpkg"}


@dataclass(frozen=True)
class AoiFeature:
    unit_id: str
    geometry_wkt: str
    properties: dict[str, Any]


def resolve_aoi_path(aoi_dir: Path, aoi_filename: str) -> Path:
    aoi_path = aoi_dir / aoi_filename
    if not aoi_path.exists():
        raise FileNotFoundError(
            f"AOI file was not found: {aoi_path}. Put AOI files in {aoi_dir}."
        )
    return aoi_path


# --- AOI validation ---

def validate_aoi(
    aoi_path: Path,
    unit_id_column: str,
    *,
    aoi_layer: str | None = None,
) -> None:
    suffix = aoi_path.suffix.lower()
    if suffix not in SUPPORTED_AOI_EXTENSIONS:
        supported = ", ".join(sorted(SUPPORTED_AOI_EXTENSIONS))
        raise ValueError(
            f"Unsupported AOI file type '{suffix}' for {aoi_path}. "
            f"Supported AOI file types: {supported}."
        )

    if suffix in {".geojson", ".json"}:
        validate_geojson_aoi(aoi_path, unit_id_column)
        return

    if suffix == ".csv":
        validate_csv_wkt_aoi(aoi_path, unit_id_column)
        return

    if suffix == ".gpkg":
        validate_gpkg_aoi(aoi_path, unit_id_column, aoi_layer)


def validate_geojson_aoi(aoi_path: Path, unit_id_column: str) -> None:
    with aoi_path.open(encoding="utf-8") as file:
        geojson = json.load(file)

    features = geojson.get("features", [])
    if not features:
        raise ValueError(f"AOI file has no features: {aoi_path}.")

    first_properties = features[0].get("properties", {})
    if unit_id_column not in first_properties:
        available_columns = ", ".join(sorted(first_properties)) or "none"
        raise ValueError(
            f"Unit id column '{unit_id_column}' was not found in {aoi_path}. "
            f"Available columns in the first feature: {available_columns}."
        )


def validate_csv_wkt_aoi(
    aoi_path: Path,
    unit_id_column: str,
) -> None:
    with aoi_path.open(newline="", encoding="utf-8") as file:
        reader = csv.DictReader(file)
        columns = reader.fieldnames or []
        first_row = next(reader, None)

    if not columns:
        raise ValueError(f"AOI CSV has no header row: {aoi_path}.")

    if first_row is None:
        raise ValueError(f"AOI CSV has no data rows: {aoi_path}.")

    require_column(aoi_path, unit_id_column, columns, "unit id")

    geometry_column = find_wkt_column(columns, first_row)
    if geometry_column is None:
        raise ValueError(
            f"Could not find a WKT geometry column in {aoi_path}. "
            "The program looks for common geometry column names and WKT-looking values."
        )

    require_column(aoi_path, geometry_column, columns, "WKT geometry")

    geometry_value = first_row.get(geometry_column, "")
    if not looks_like_wkt(geometry_value):
        raise ValueError(
            f"Column '{geometry_column}' in {aoi_path} does not look like WKT "
            "in the first data row."
        )


def validate_gpkg_aoi(
    aoi_path: Path,
    unit_id_column: str,
    aoi_layer: str | None = None,
) -> None:
    try:
        import geopandas as gpd
    except ImportError as error:
        raise ImportError(
            "Reading GeoPackage AOIs requires geopandas. Install the GIS "
            "dependencies before using .gpkg AOI files."
        ) from error

    geo_data = gpd.read_file(aoi_path, layer=aoi_layer)
    if geo_data.empty:
        layer_message = f" layer '{aoi_layer}'" if aoi_layer else ""
        raise ValueError(f"AOI GeoPackage{layer_message} has no features: {aoi_path}.")

    require_column(aoi_path, unit_id_column, list(geo_data.columns), "unit id")


def validate_unit_id_column(aoi_path: Path, unit_id_column: str) -> None:
    validate_aoi(aoi_path, unit_id_column)


# --- AOI loading ---

def load_aoi_features(
    aoi_path: Path,
    unit_id_column: str,
    *,
    aoi_layer: str | None = None,
) -> list[AoiFeature]:
    # Clients receive the same AOI feature shape no matter the input file type.
    validate_aoi(
        aoi_path,
        unit_id_column,
        aoi_layer=aoi_layer,
    )

    suffix = aoi_path.suffix.lower()
    if suffix in {".geojson", ".json"}:
        return load_geojson_features(aoi_path, unit_id_column)

    if suffix == ".csv":
        return load_csv_wkt_features(aoi_path, unit_id_column)

    if suffix == ".gpkg":
        return load_gpkg_features(aoi_path, unit_id_column, aoi_layer)

    raise ValueError(f"Unsupported AOI file type '{suffix}' for {aoi_path}.")


def load_geojson_features(aoi_path: Path, unit_id_column: str) -> list[AoiFeature]:
    try:
        from shapely.geometry import shape
    except ImportError as error:
        raise ImportError(
            "Reading GeoJSON AOI geometries requires shapely. Install the GIS "
            "dependencies before using GeoJSON AOI files for extraction."
        ) from error

    with aoi_path.open(encoding="utf-8") as file:
        geojson = json.load(file)

    features = []
    for feature in geojson["features"]:
        properties = feature.get("properties", {})
        geometry = shape(feature["geometry"])
        features.append(
            AoiFeature(
                unit_id=normalize_unit_id(properties[unit_id_column]),
                geometry_wkt=geometry.wkt,
                properties=properties,
            )
        )

    return features


def load_csv_wkt_features(
    aoi_path: Path,
    unit_id_column: str,
) -> list[AoiFeature]:
    with aoi_path.open(newline="", encoding="utf-8") as file:
        reader = csv.DictReader(file)
        columns = reader.fieldnames or []
        rows = list(reader)
        geometry_column = find_wkt_column(columns, rows[0] if rows else None)
        if geometry_column is None:
            raise ValueError(f"Could not find a WKT geometry column in {aoi_path}.")

        return [
            AoiFeature(
                unit_id=normalize_unit_id(row[unit_id_column]),
                geometry_wkt=row[geometry_column],
                properties=dict(row),
            )
            for row in rows
        ]


def load_gpkg_features(
    aoi_path: Path,
    unit_id_column: str,
    aoi_layer: str | None = None,
) -> list[AoiFeature]:
    try:
        import geopandas as gpd
    except ImportError as error:
        raise ImportError(
            "Reading GeoPackage AOIs requires geopandas. Install the GIS "
            "dependencies before using .gpkg AOI files."
        ) from error

    geo_data = gpd.read_file(aoi_path, layer=aoi_layer)
    return [
        AoiFeature(
            unit_id=normalize_unit_id(row[unit_id_column]),
            geometry_wkt=row.geometry.wkt,
            properties=row.drop(labels="geometry").to_dict(),
        )
        for _, row in geo_data.iterrows()
    ]


# --- Unit id normalization ---

def normalize_unit_id(value: Any) -> str:
    # Keep numeric identifiers stable when GIS/CSV readers convert them to floats.
    if isinstance(value, int):
        return str(value)

    if isinstance(value, float) and is_near_integer(value):
        return str(int(round(value)))

    text = str(value).strip()
    try:
        parsed = float(text)
    except ValueError:
        return text
    if is_near_integer(parsed):
        return str(int(round(parsed)))

    return text


def is_near_integer(value: float) -> bool:
    if not math.isfinite(value):
        return False
    return math.isclose(value, round(value), abs_tol=0.000001)


# --- CSV WKT detection ---

def find_default_wkt_column(columns: list[str]) -> str | None:
    lowered_columns = {column.lower(): column for column in columns}
    for candidate in DEFAULT_WKT_COLUMNS:
        if candidate in lowered_columns:
            return lowered_columns[candidate]
    return None


def find_wkt_column(columns: list[str], sample_row: dict[str, str] | None) -> str | None:
    # CSV geometry is auto-detected by common column names first, then values.
    default_column = find_default_wkt_column(columns)
    if default_column is not None:
        return default_column

    if sample_row is None:
        return None

    for column in columns:
        if looks_like_wkt(sample_row.get(column)):
            return column

    return None


def looks_like_wkt(value: str | None) -> bool:
    if value is None:
        return False

    normalized = value.strip().upper()
    return normalized.startswith(
        (
            "POINT",
            "LINESTRING",
            "POLYGON",
            "MULTIPOINT",
            "MULTILINESTRING",
            "MULTIPOLYGON",
            "GEOMETRYCOLLECTION",
        )
    )


def require_column(
    aoi_path: Path,
    column: str,
    available_columns: list[str],
    column_role: str,
) -> None:
    if column in available_columns:
        return

    available = ", ".join(sorted(available_columns)) or "none"
    raise ValueError(
        f"The {column_role} column '{column}' was not found in {aoi_path}. "
        f"Available columns: {available}."
    )
