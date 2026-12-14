# scripts/validation_geography.py
# Role: share county geography preparation across validation stages
# Author: Dennies Bor
# Description: assigns MHTran substations to counties, records exposure
#              support, and exposes the validated producer identity.

from __future__ import annotations

import json
from pathlib import Path

import geopandas as gpd
import numpy as np
import pandas as pd
from pyproj import CRS
from pyproj import Transformer
from shapely.ops import transform as transform_geometry

from validation_contract import CONTRACT_FILENAME
from validation_contract import validation_artifact_path
from validation_core import normalize_county_geoids
from validation_core import summarize_county_exposure

NAD83_TO_WGS84_OPERATION = "EPSG:1188"


def _validate_geometry_coordinates(
    frame: gpd.GeoDataFrame,
    label: str,
) -> None:
    coordinates = frame.get_coordinates().to_numpy()
    if not coordinates.size or not np.isfinite(coordinates).all():
        raise ValueError(f"{label} has empty or nonfinite coordinates")
    if not frame.geometry.is_valid.all():
        raise ValueError(f"{label} has invalid geometries")


def load_counties(path: Path) -> gpd.GeoDataFrame:
    if not path.is_file():
        raise FileNotFoundError(f"county boundary file not found: {path}")
    source = gpd.read_file(path)
    missing = sorted({"GEOID", "geometry"} - set(source.columns))
    if missing:
        raise ValueError(f"county boundary fields missing: {missing}")
    counties = source[["GEOID", "geometry"]].copy()
    if counties.crs is None:
        raise ValueError("county boundary CRS is missing")
    counties["GEOID"] = normalize_county_geoids(
        counties["GEOID"],
        "county boundary",
    )
    if counties.duplicated("GEOID").any():
        raise ValueError("county boundary file has duplicate GEOIDs")
    if counties.geometry.isna().any() or counties.geometry.is_empty.any():
        raise ValueError("county boundary has missing or empty geometries")
    _validate_geometry_coordinates(counties, "county boundary")
    return counties


def counties_in_wgs84(
    counties: gpd.GeoDataFrame,
) -> gpd.GeoDataFrame:
    if counties.crs is None:
        raise ValueError("county boundary CRS is missing")
    source_crs = CRS.from_user_input(counties.crs)
    wgs84 = CRS.from_epsg(4326)
    if source_crs == wgs84:
        converted = counties.copy()
    elif source_crs == CRS.from_epsg(4269):
        transformer = Transformer.from_pipeline(
            NAD83_TO_WGS84_OPERATION
        )
        geometry = counties.geometry.map(
            lambda item: transform_geometry(transformer.transform, item)
        )
        converted = gpd.GeoDataFrame(
            counties.drop(columns="geometry"),
            geometry=geometry,
            crs=wgs84,
        )
    else:
        raise ValueError(
            "county boundary CRS must be EPSG:4269 or EPSG:4326, "
            f"got {source_crs.to_string()}"
        )
    _validate_geometry_coordinates(converted, "converted county boundary")
    return converted


def assign_substations_to_counties(
    counties: gpd.GeoDataFrame,
    substations: pd.DataFrame,
) -> gpd.GeoDataFrame:
    missing = sorted({"lon", "lat"} - set(substations.columns))
    if missing:
        raise ValueError(f"substation coordinate fields missing: {missing}")
    prepared = substations.copy().reset_index(drop=True)
    prepared["lon"] = pd.to_numeric(prepared["lon"], errors="raise")
    prepared["lat"] = pd.to_numeric(prepared["lat"], errors="raise")
    coordinates = prepared[["lon", "lat"]].to_numpy()
    if not coordinates.size or not np.isfinite(coordinates).all():
        raise ValueError("substation coordinates are empty or nonfinite")
    if not prepared["lon"].between(-180, 180).all():
        raise ValueError("substation longitude is outside -180 to 180")
    if not prepared["lat"].between(-90, 90).all():
        raise ValueError("substation latitude is outside -90 to 90")

    source_crs = CRS.from_user_input(counties.crs)
    if source_crs == CRS.from_epsg(4269):
        area = Transformer.from_pipeline(
            NAD83_TO_WGS84_OPERATION
        ).area_of_use
        in_operation_area = (
            prepared["lon"].between(area.west, area.east)
            & prepared["lat"].between(area.south, area.north)
        )
        if not in_operation_area.all():
            raise ValueError(
                "substation coordinates fall outside the declared "
                f"{NAD83_TO_WGS84_OPERATION} operation area"
            )

    prepared["_substation_row"] = np.arange(len(prepared))
    points = gpd.GeoDataFrame(
        prepared,
        geometry=gpd.points_from_xy(
            prepared["lon"],
            prepared["lat"],
        ),
        crs="EPSG:4326",
    )
    converted_counties = counties_in_wgs84(counties)
    assigned = gpd.sjoin(
        points,
        converted_counties,
        how="inner",
        predicate="intersects",
    )
    if assigned.duplicated("_substation_row").any():
        raise ValueError(
            "a substation intersects more than one county boundary"
        )
    return assigned.drop(
        columns=["index_right", "_substation_row"],
        errors="ignore",
    )


def substation_geography_support(
    counties: gpd.GeoDataFrame,
    artifact_path: Path,
) -> dict[str, int]:
    substations = pd.read_parquet(
        artifact_path,
        columns=["lon", "lat"],
    )
    assigned = assign_substations_to_counties(counties, substations)
    return {
        "substation_count": len(substations),
        "assigned_substation_count": len(assigned),
        "unassigned_substation_count": len(substations) - len(assigned),
        "assigned_county_count": assigned["GEOID"].nunique(),
    }


def county_exposure(
    counties: gpd.GeoDataFrame,
    model_dir: Path,
    hazard_name: str,
    hazard: dict[str, object],
) -> pd.DataFrame:
    artifact_path = validation_artifact_path(model_dir, hazard)
    predictor = str(hazard["predictor_field"])
    substations = pd.read_parquet(
        artifact_path,
        columns=["lon", "lat", predictor],
    )
    assigned = assign_substations_to_counties(counties, substations)
    assigned["GEOID"] = assigned["GEOID"].astype("string").str.zfill(5)
    summary = summarize_county_exposure(assigned, predictor)
    summary.insert(0, "hazard", hazard_name)
    summary["predictor_field"] = predictor
    summary["predictor_unit"] = str(hazard["predictor_unit"])
    summary["predictor_basis"] = str(hazard["predictor_basis"])
    summary["substation_artifact"] = str(hazard["substation_artifact"])
    return summary


def contract_identity(model_dir: Path) -> dict[str, object]:
    payload = json.loads(
        (model_dir / CONTRACT_FILENAME).read_text(encoding="utf-8")
    )
    return {
        "schema_version": payload["schema_version"],
        "risk_contract_version": payload["risk_contract_version"],
        "model_output_bundle_sha256": payload[
            "model_output_bundle_sha256"
        ],
        "producer_state": payload["producer_state"],
    }
