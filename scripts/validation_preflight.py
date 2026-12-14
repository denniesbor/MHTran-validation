# scripts/validation_preflight.py
# Role: check validation input readiness without running an analysis
# Author: Dennies Bor
# Description: verifies the MHTran contract bundle and reports missing
#              EAGLE-I, NOAA, county, and supplemental pilot inputs.

from __future__ import annotations

import argparse
import json
from datetime import datetime
from datetime import timezone
from pathlib import Path

from validation_contract import CONTRACT_FILENAME
from validation_contract import load_validation_hazards
from validation_contract import validation_artifact_path
from validation_core import atomic_write_json
from validation_core import inspect_eaglei_geoids
from validation_core import inspect_noaa_county_geoids
from validation_core import load_coverage_history
from validation_core import load_dqi
from validation_core import load_modeled_customers
from validation_core import select_eaglei_files
from validation_core import select_noaa_files
from validation_geography import contract_identity
from validation_geography import load_counties
from validation_geography import substation_geography_support


def parse_arguments() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Check validation input readiness without running or "
            "writing validation results."
        )
    )
    parser.add_argument("--data-dir", type=Path, default=Path("Data"))
    parser.add_argument(
        "--model-dir",
        type=Path,
        default=Path("Data/model_output/data/hotspots"),
    )
    parser.add_argument(
        "--county-file",
        type=Path,
        default=Path(
            "Data/county_boundaries/cb_2018_us_county_500k.zip"
        ),
    )
    parser.add_argument("--start-year", type=int, default=2018)
    parser.add_argument("--end-year", type=int, default=2022)
    parser.add_argument("--min-state-coverage", type=float, default=0.80)
    parser.add_argument("--min-dqi", type=float, default=70.0)
    parser.add_argument("--chunk-size", type=int, default=500_000)
    parser.add_argument(
        "--output",
        type=Path,
        help="Optional path for an atomic JSON preflight report.",
    )
    return parser.parse_args()


def _year_files(
    label: str,
    directory: Path,
    selector,
    start_year: int,
    end_year: int,
) -> tuple[dict[str, object], list[str], list[Path]]:
    try:
        paths = selector(directory, start_year, end_year)
    except (FileNotFoundError, ValueError) as error:
        return (
            {
                "ready": False,
                "directory": str(directory),
                "error": str(error),
                "files": [],
            },
            [f"{label}: {error}"],
            [],
        )
    return (
        {
            "ready": True,
            "directory": str(directory),
            "files": [
                {
                    "path": str(path),
                    "size_bytes": path.stat().st_size,
                }
                for path in paths
            ],
        },
        [],
        paths,
    )


def _geography_comparison(
    source_geoids: list[str],
    boundary_geoids: set[str],
) -> dict[str, object]:
    source = set(source_geoids)
    missing = sorted(source - boundary_geoids)
    return {
        "source_county_count": len(source),
        "matched_county_count": len(source & boundary_geoids),
        "missing_from_boundary_count": len(missing),
        "missing_from_boundary": missing,
    }


def _identifier_support(
    source_geoids: list[str],
    support_geoids: list[str],
) -> dict[str, object]:
    source = set(source_geoids)
    support = set(support_geoids)
    missing = sorted(source - support)
    return {
        "source_county_count": len(source),
        "matched_county_count": len(source & support),
        "missing_from_support_count": len(missing),
        "missing_from_support": missing,
    }


def _supplement_report(
    name: str,
    path: Path,
    loader,
) -> tuple[dict[str, object], object | None, str | None]:
    report: dict[str, object] = {
        "name": name,
        "ready": False,
        "path": str(path),
        "size_bytes": path.stat().st_size if path.is_file() else None,
    }
    if not path.is_file():
        return report, None, f"EAGLE-I supplement missing: {path}"
    try:
        frame = loader(path)
    except (ValueError, UnicodeError) as error:
        report["error"] = str(error)
        return report, None, f"EAGLE-I supplement {name}: {error}"
    report["ready"] = True
    report["row_count"] = len(frame)
    return report, frame, None


def build_preflight(
    data_dir: Path,
    model_dir: Path,
    county_file: Path,
    start_year: int,
    end_year: int,
    min_state_coverage: float,
    min_dqi: float,
    chunk_size: int = 500_000,
) -> dict[str, object]:
    if not 0 <= min_state_coverage <= 1:
        raise ValueError("minimum state coverage must be from zero to one")
    if not 0 <= min_dqi <= 100:
        raise ValueError("minimum DQI must be from zero to 100")
    if start_year > end_year:
        raise ValueError("start year must not exceed end year")
    if chunk_size < 1:
        raise ValueError("preflight chunk size must be positive")

    blockers: list[str] = []
    contract_path = model_dir / CONTRACT_FILENAME
    model_report: dict[str, object] = {
        "ready": False,
        "artifact_ready": False,
        "geography_ready": False,
        "contract_path": str(contract_path),
        "contract_identity": None,
        "artifacts": [],
        "geography_support": [],
    }
    hazards: dict[str, dict[str, object]] = {}
    artifact_paths: dict[str, Path] = {}
    try:
        hazards = load_validation_hazards(model_dir)
        model_report["contract_identity"] = contract_identity(model_dir)
        artifact_reports = []
        for hazard_name, hazard in hazards.items():
            try:
                path = validation_artifact_path(model_dir, hazard)
                artifact_paths[hazard_name] = path
                artifact_reports.append(
                    {
                        "hazard": hazard_name,
                        "ready": True,
                        "path": str(path),
                        "size_bytes": path.stat().st_size,
                        "sha256": hazard["substation_artifact_sha256"],
                    }
                )
            except (FileNotFoundError, ValueError) as error:
                artifact_reports.append(
                    {
                        "hazard": hazard_name,
                        "ready": False,
                        "error": str(error),
                    }
                )
                blockers.append(f"model artifact {hazard_name}: {error}")
        model_report["artifacts"] = artifact_reports
        model_report["artifact_ready"] = all(
            item["ready"]
            for item in artifact_reports
        )
    except (FileNotFoundError, ValueError, json.JSONDecodeError) as error:
        model_report["error"] = str(error)
        blockers.append(f"model contract: {error}")

    eagle_dir = data_dir / "eaglei_outages"
    noaa_dir = data_dir / "NOAA storms data"
    eagle_report, eagle_blockers, eagle_paths = _year_files(
        "EAGLE-I",
        eagle_dir,
        select_eaglei_files,
        start_year,
        end_year,
    )
    noaa_report, noaa_blockers, noaa_paths = _year_files(
        "NOAA",
        noaa_dir,
        select_noaa_files,
        start_year,
        end_year,
    )
    blockers.extend(eagle_blockers)
    blockers.extend(noaa_blockers)

    supplement_reports = []
    supplement_frames: dict[str, object] = {}
    supplement_specs = (
        ("coverage_history.csv", load_coverage_history),
        ("DQI.csv", load_dqi),
        ("MCC.csv", load_modeled_customers),
    )
    for filename, loader in supplement_specs:
        report, frame, error = _supplement_report(
            filename,
            eagle_dir / filename,
            loader,
        )
        supplement_reports.append(report)
        if frame is not None:
            supplement_frames[filename] = frame
        if error is not None:
            blockers.append(error)
    supplements_ready = all(item["ready"] for item in supplement_reports)

    counties = None
    county_report: dict[str, object] = {
        "ready": False,
        "path": str(county_file),
        "size_bytes": (
            county_file.stat().st_size if county_file.is_file() else None
        ),
    }
    if not county_file.is_file():
        blockers.append(f"county boundary file missing: {county_file}")
    else:
        try:
            counties = load_counties(county_file)
            county_report.update(
                {
                    "ready": True,
                    "county_count": len(counties),
                    "crs": counties.crs.to_string(),
                }
            )
        except (OSError, ValueError) as error:
            county_report["error"] = str(error)
            blockers.append(f"county boundary: {error}")

    boundary_geoids = (
        set(counties["GEOID"])
        if counties is not None
        else set()
    )
    eagle_geoids: list[str] = []
    if eagle_paths:
        try:
            inspection = inspect_eaglei_geoids(
                eagle_paths,
                chunksize=chunk_size,
            )
            eagle_report["schema_ready"] = True
            eagle_report["row_count"] = inspection["row_count"]
            eagle_report["county_count"] = inspection["county_count"]
            eagle_geoids = inspection["geoids"]
            if counties is not None:
                comparison = _geography_comparison(
                    inspection["geoids"],
                    boundary_geoids,
                )
                eagle_report["boundary_support"] = comparison
                if comparison["missing_from_boundary_count"]:
                    blockers.append(
                        "EAGLE-I geography: county boundary is missing "
                        f"{comparison['missing_from_boundary_count']} "
                        "observed GEOIDs"
                    )
                    eagle_report["ready"] = False
        except (OSError, ValueError) as error:
            eagle_report["schema_ready"] = False
            eagle_report["ready"] = False
            eagle_report["error"] = str(error)
            blockers.append(f"EAGLE-I schema: {error}")

    if noaa_paths:
        try:
            inspection = inspect_noaa_county_geoids(noaa_paths)
            noaa_report["schema_ready"] = True
            noaa_report["county_row_count"] = inspection[
                "county_row_count"
            ]
            noaa_report["unattributable_county_row_count"] = inspection[
                "unattributable_county_row_count"
            ]
            noaa_report["county_count"] = inspection["county_count"]
            if counties is not None:
                comparison = _geography_comparison(
                    inspection["geoids"],
                    boundary_geoids,
                )
                comparison["readiness_effect"] = "diagnostic_only"
                noaa_report["boundary_support"] = comparison
        except (OSError, ValueError) as error:
            noaa_report["schema_ready"] = False
            noaa_report["ready"] = False
            noaa_report["error"] = str(error)
            blockers.append(f"NOAA schema: {error}")

    if counties is not None and "MCC.csv" in supplement_frames:
        customer_geoids = supplement_frames["MCC.csv"]["GEOID"].tolist()
        county_report["modeled_customer_support"] = _geography_comparison(
            customer_geoids,
            boundary_geoids,
        )
        county_report["modeled_customer_support"][
            "readiness_effect"
        ] = "diagnostic_only"
    if eagle_geoids and "MCC.csv" in supplement_frames:
        customer_geoids = supplement_frames["MCC.csv"]["GEOID"].tolist()
        eagle_report["modeled_customer_support"] = _identifier_support(
            eagle_geoids,
            customer_geoids,
        )
        eagle_report["modeled_customer_support"][
            "readiness_effect"
        ] = "diagnostic_only_sensitivity_denominator"

    if counties is not None and model_report["artifact_ready"]:
        support_reports = []
        for hazard_name, path in artifact_paths.items():
            try:
                support = substation_geography_support(counties, path)
                ready = support["unassigned_substation_count"] == 0
                report = {
                    "hazard": hazard_name,
                    "ready": ready,
                    **support,
                }
                if not ready:
                    blockers.append(
                        f"model geography {hazard_name}: "
                        f"{support['unassigned_substation_count']} "
                        "substations are outside county support"
                    )
            except (OSError, ValueError) as error:
                report = {
                    "hazard": hazard_name,
                    "ready": False,
                    "error": str(error),
                }
                blockers.append(f"model geography {hazard_name}: {error}")
            support_reports.append(report)
        model_report["geography_support"] = support_reports
        model_report["geography_ready"] = all(
            item["ready"] for item in support_reports
        )
    model_report["ready"] = bool(
        model_report["artifact_ready"]
        and model_report["geography_ready"]
    )

    external_report = {
        "eaglei": eagle_report,
        "noaa": noaa_report,
        "eaglei_supplements": supplement_reports,
        "county_boundary": county_report,
    }
    stage1_ready = bool(
        model_report["ready"]
        and eagle_report["ready"]
        and supplements_ready
        and county_report["ready"]
    )
    stage2_ready = bool(stage1_ready and noaa_report["ready"])
    return {
        "preflight_schema_version": "1.1.0",
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "configuration": {
            "start_year": start_year,
            "end_year": end_year,
            "min_state_coverage": min_state_coverage,
            "min_dqi": min_dqi,
            "county_attribution": "CZ_TYPE_C_primary",
            "heavy_rain_primary": False,
            "primary_hazard_count": 9,
            "sensitivity_hazard_count": 7,
            "gwr_enabled": False,
            "modeled_customer_denominator": "MCC_2022_static_sensitivity",
            "missing_modeled_customer_rule": (
                "retain_primary_set_normalized_sensitivities_missing"
            ),
        },
        "model_inputs": model_report,
        "external_inputs": external_report,
        "readiness": {
            "stage1": stage1_ready,
            "stage2": stage2_ready,
            "stage3": stage1_ready,
        },
        "blockers": blockers,
    }


def main() -> None:
    arguments = parse_arguments()
    report = build_preflight(
        data_dir=arguments.data_dir,
        model_dir=arguments.model_dir,
        county_file=arguments.county_file,
        start_year=arguments.start_year,
        end_year=arguments.end_year,
        min_state_coverage=arguments.min_state_coverage,
        min_dqi=arguments.min_dqi,
        chunk_size=arguments.chunk_size,
    )
    if arguments.output is None:
        print(json.dumps(report, indent=2, sort_keys=True))
    else:
        atomic_write_json(report, arguments.output)
        print(f"Validation preflight written to {arguments.output}")


if __name__ == "__main__":
    main()
