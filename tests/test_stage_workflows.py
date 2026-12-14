# tests/test_stage_workflows.py
# Role: verify cross-stage validation workflow behavior
# Author: Dennies Bor
# Description: tests chunked year inputs, supported attribution zeros,
#              declared windows, and residual spatial diagnostics.

from __future__ import annotations

import json
import sys
from pathlib import Path

import geopandas as gpd
import pandas as pd
import pytest
from shapely.geometry import box

SCRIPTS_DIR = Path(__file__).resolve().parents[1] / "scripts"
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

from stage1_validation import evaluate as evaluate_stage1
from stage1_validation import parse_arguments as parse_stage1_arguments
from stage2_validation import controlled_attributed_outcomes
from stage2_validation import load_noaa_details
from stage2_validation import parse_arguments as parse_stage2_arguments
from stage2_validation import resolve_windows
import stage3_validation
from stage3_validation import parse_arguments as parse_stage3_arguments
from stage3_validation import queen_neighbors
from stage3_validation import residual_spatial_statistics
from validation_core import select_noaa_files
from validation_core import summarize_eaglei_files
from validation_geography import assign_substations_to_counties
from validation_geography import counties_in_wgs84
from validation_preflight import build_preflight
from validation_preflight import parse_arguments as parse_preflight_arguments


def test_chunked_eaglei_summary_spans_declared_year_files(tmp_path) -> None:
    pd.DataFrame(
        {
            "fips_code": ["01001", "01001"],
            "run_start_time": [
                "2018-01-01 00:00",
                "2018-01-01 00:15",
            ],
            "sum": [2, 3],
        }
    ).to_csv(tmp_path / "eaglei_outages_2018.csv", index=False)
    pd.DataFrame(
        {
            "fips_code": ["01001"],
            "run_start_time": ["2019-01-01 00:00"],
            "customers_out": [4],
        }
    ).to_csv(tmp_path / "eaglei_outages_2019.csv", index=False)

    summary = summarize_eaglei_files(
        [
            tmp_path / "eaglei_outages_2018.csv",
            tmp_path / "eaglei_outages_2019.csv",
        ],
        chunksize=1,
    )

    assert summary["year"].tolist() == [2018, 2019]
    assert summary["positive_outage_observation_count"].tolist() == [2, 1]
    assert summary["customer_outage_sample_sum"].tolist() == [5, 4]


def test_requires_exact_noaa_year_sequence(tmp_path) -> None:
    (tmp_path / "StormEvents_details-ftp_v1.0_d2018_c1.csv").touch()
    (tmp_path / "StormEvents_details-ftp_v1.0_d2020_c1.csv.gz").touch()

    with pytest.raises(FileNotFoundError, match=r"missing \[2019\]"):
        select_noaa_files(tmp_path, 2018, 2020)


def test_selects_plain_and_gzip_noaa_details_files(tmp_path) -> None:
    plain = tmp_path / "StormEvents_details-ftp_v1.0_d2018_c1.csv"
    compressed = tmp_path / "StormEvents_details-ftp_v1.0_d2019_c1.csv.gz"
    unrelated = tmp_path / "StormEvents_details-ftp_v1.0_d2020_c1.csv.zip"
    plain.touch()
    compressed.touch()
    unrelated.touch()

    assert select_noaa_files(tmp_path, 2018, 2019) == [
        plain,
        compressed,
    ]


def test_loads_gzip_noaa_details_file(tmp_path) -> None:
    path = tmp_path / "StormEvents_details-ftp_v1.0_d2018_c1.csv.gz"
    pd.DataFrame(
        {
            "BEGIN_DATE_TIME": ["01-JAN-18 00:00:00"],
            "END_DATE_TIME": ["01-JAN-18 01:00:00"],
            "STATE": ["ALABAMA"],
            "CZ_TYPE": ["C"],
            "CZ_FIPS": [1],
            "CZ_TIMEZONE": ["CST-6"],
            "EVENT_TYPE": ["Flood"],
            "EVENT_ID": [1],
            "EPISODE_ID": [2],
        }
    ).to_csv(path, index=False, compression="gzip")

    details = load_noaa_details([path])

    assert details.loc[0, "EVENT_TYPE"] == "Flood"


def test_stage2_zero_is_only_added_inside_complete_support() -> None:
    support = pd.DataFrame(
        {
            "GEOID": ["01001", "01001", "01003", "01003"],
            "year": [2018, 2019, 2018, 2019],
        }
    )
    attributed = pd.DataFrame(
        {
            "GEOID": ["01001"],
            "year": [2018],
            "positive_outage_observation_count": [2],
            "customer_outage_sample_sum": [20],
            "concurrent_attributed_observation_count": [1],
        }
    )
    coverage = pd.DataFrame(
        {
            "state": ["AL", "AL"],
            "year": [2018, 2019],
            "min_pct_covered": [0.8, 0.8],
        }
    )
    dqi = pd.DataFrame(
        {
            "fema": [4, 4],
            "year": [2018, 2019],
            "dqi": [75, 75],
        }
    )
    customers = pd.DataFrame(
        {
            "GEOID": ["01001", "01003"],
            "modeled_customers_2022": [100, 200],
        }
    )

    outcomes, controlled = controlled_attributed_outcomes(
        attributed,
        support,
        coverage,
        dqi,
        customers,
        min_state_coverage=0.75,
        min_dqi=70,
        years=[2018, 2019],
    )

    values = outcomes.set_index("GEOID")
    assert values.loc["01001", "positive_outage_observation_count"] == 2
    assert values.loc["01003", "positive_outage_observation_count"] == 0
    assert len(controlled) == 4


def test_stage2_window_overrides_are_explicit_and_sorted() -> None:
    windows = resolve_windows(
        ["flood", "landslide"],
        ["flood=48,0,24"],
    )

    assert windows["flood"] == (0, 24, 48)
    assert windows["landslide"] == (0, 48, 96)


def test_stage1_declares_primary_and_sensitivity_exposure_roles() -> None:
    exposure = pd.DataFrame(
        {
            "hazard": ["tornado"] * 3,
            "GEOID": ["01001", "01003", "02013"],
            "max_exposure": [1.0, 1.0, 1.0],
            "mean_exposure": [1.0, 1.0, 1.0],
        }
    )
    outcomes = pd.DataFrame(
        {
            "GEOID": ["01001", "01003", "02013"],
            "positive_outage_observation_count": [1.0, 2.0, 3.0],
            "customer_outage_sample_sum": [2.0, 3.0, 4.0],
            "positive_observations_per_1000_covered_customer_years": [
                3.0,
                4.0,
                5.0,
            ],
            "recorded_customer_outage_hours_per_covered_customer_year": [
                4.0,
                5.0,
                6.0,
            ],
        }
    )

    correlations, hotspots = evaluate_stage1(
        exposure,
        outcomes,
        permutations=9,
        seed=3,
        hotspot_fraction=0.05,
    )

    roles = {
        row["exposure_summary"]: row["exposure_role"]
        for row in correlations
    }
    assert roles == {
        "max_exposure": "primary_exposure_metric",
        "mean_exposure": "declared_exposure_sensitivity",
    }
    assert all(
        row["analysis_status"] == "unevaluable_constant_modeled_value"
        for row in correlations
    )
    assert all(
        row["analysis_status"] == "unevaluable_constant_modeled_value"
        for row in hotspots
    )


def test_stage3_queen_neighbors_and_residual_test() -> None:
    counties = gpd.GeoDataFrame(
        {
            "GEOID": ["01001", "01003", "01005", "01007"],
            "geometry": [
                box(0, 0, 1, 1),
                box(1, 0, 2, 1),
                box(2, 0, 3, 1),
                box(3, 0, 4, 1),
            ],
        },
        crs="EPSG:4326",
    )
    validation = pd.DataFrame(
        {
            "GEOID": counties["GEOID"],
            "multi_hazard_score": [0.1, 0.4, 0.6, 0.9],
            "positive_outage_observation_count": [1, 4, 3, 8],
        }
    )

    neighbors = queen_neighbors(counties)
    result = residual_spatial_statistics(
        counties,
        validation,
        "positive_outage_observation_count",
        permutations=19,
        seed=3,
    )

    assert neighbors[0] == [1]
    assert set(neighbors[1]) == {0, 2}
    assert result["complete_county_count"] == 4
    assert 0 < result["residual_morans_permutation_p_value"] <= 1


def test_stage3_outputs_agree_on_primary_composite(tmp_path, monkeypatch) -> None:
    monkeypatch.setattr(sys, "argv", ["stage3", "--permutations", "9"])
    arguments = parse_stage3_arguments()
    arguments.data_dir = tmp_path
    arguments.output_dir = tmp_path / "results"
    supplements = tmp_path / "eaglei_outages"
    supplements.mkdir()
    for name in ("coverage_history.csv", "DQI.csv", "MCC.csv"):
        (supplements / name).touch()
    geoids = ["01001", "01003", "01005", "01007"]
    counties = gpd.GeoDataFrame(
        {"GEOID": geoids, "geometry": [box(i, 0, i + 1, 1) for i in range(4)]},
        crs="EPSG:4326",
    )
    outcomes = pd.DataFrame({"GEOID": geoids})
    for column in stage3_validation.PRIMARY_OUTCOMES:
        outcomes[column] = [1.0, 4.0, 3.0, 8.0]
    controlled = pd.DataFrame(
        {"GEOID": geoids, "quality_eligible": True,
         "customer_normalization_eligible": True}
    )
    exposures = pd.DataFrame(
        {"GEOID": geoids, "max_exposure": [0.1, 0.4, 0.6, 0.9],
         "mean_exposure": [0.1, 0.3, 0.5, 0.8]}
    )
    replacements = {
        "parse_arguments": lambda: arguments,
        "load_validation_hazards": lambda *a: {str(i): {} for i in range(9)},
        "select_eaglei_files": lambda *a: [],
        "summarize_eaglei_files": lambda *a, **k: controlled,
        "load_coverage_history": lambda *a: None,
        "load_dqi": lambda *a: None,
        "load_modeled_customers": lambda *a: None,
        "attach_quality_controls": lambda *a, **k: controlled,
        "aggregate_quality_controlled_outcomes": lambda *a, **k: outcomes,
        "load_counties": lambda *a: counties,
        "county_exposure": lambda *a: exposures.copy(),
        "validation_artifact_path": lambda *a: tmp_path / "artifact",
        "contract_identity": lambda *a: {},
        "repository_source_state": lambda *a: {},
        "run_manifest": lambda **k: {"configuration": k["configuration"]},
    }
    for name, replacement in replacements.items():
        monkeypatch.setattr(stage3_validation, name, replacement)

    stage3_validation.main()

    for name in ("county_composites.csv", "correlations.csv", "hotspots.csv",
                 "residual_spatial_autocorrelation.csv"):
        result = pd.read_csv(arguments.output_dir / name)
        expected = result.exposure_summary.eq("max_exposure") & result.minimum_hazard_count.eq(9)
        assert expected.any()
        assert result.is_primary_composite.equals(expected), name
    manifest = json.loads((arguments.output_dir / "run_manifest.json").read_text())
    assert manifest["configuration"]["primary_composite"] == {
        "exposure_summary": "max_exposure", "minimum_hazard_count": 9
    }
    assert manifest["configuration"]["residual_moran_permutation_tie_rule"] == (
        "absolute_statistic_inclusive_with_declared_numeric_tolerance"
    )


def test_preflight_reports_missing_external_inputs(tmp_path) -> None:
    report = build_preflight(
        data_dir=tmp_path / "data",
        model_dir=tmp_path / "model",
        county_file=tmp_path / "counties.zip",
        start_year=2018,
        end_year=2022,
        min_state_coverage=0.80,
        min_dqi=70,
    )

    assert not report["readiness"]["stage1"]
    assert not report["readiness"]["stage2"]
    assert not report["readiness"]["stage3"]
    assert report["configuration"]["sensitivity_hazard_count"] == 7
    assert any("EAGLE-I" in blocker for blocker in report["blockers"])


def test_all_stage_defaults_use_approved_2018_counties(monkeypatch) -> None:
    monkeypatch.setattr(sys, "argv", ["validation-command"])

    arguments = [
        parse_stage1_arguments(),
        parse_stage2_arguments(),
        parse_stage3_arguments(),
        parse_preflight_arguments(),
    ]

    assert all(
        item.county_file.name == "cb_2018_us_county_500k.zip"
        for item in arguments
    )


def test_explicit_nad83_operation_assigns_substation() -> None:
    counties = gpd.GeoDataFrame(
        {
            "GEOID": ["01001"],
            "geometry": [box(-96, 39, -94, 41)],
        },
        crs="EPSG:4269",
    )
    substations = pd.DataFrame(
        {
            "lon": [-95.0],
            "lat": [40.0],
        }
    )

    converted = counties_in_wgs84(counties)
    assigned = assign_substations_to_counties(counties, substations)

    assert converted.crs.to_epsg() == 4326
    assert converted.geometry.is_valid.all()
    assert assigned["GEOID"].tolist() == ["01001"]


def test_preflight_blocks_observed_geoids_missing_from_boundary(
    tmp_path,
) -> None:
    data_dir = tmp_path / "data"
    eagle_dir = data_dir / "eaglei_outages"
    noaa_dir = data_dir / "NOAA storms data"
    eagle_dir.mkdir(parents=True)
    noaa_dir.mkdir(parents=True)
    pd.DataFrame(
        {
            "fips_code": ["01001"],
            "run_start_time": ["2018-01-01 00:00"],
            "customers_out": [1],
        }
    ).to_csv(eagle_dir / "eaglei_outages_2018.csv", index=False)
    pd.DataFrame(
        {
            "year": ["1/1/18"],
            "state": ["AL"],
            "total_customers": [100],
            "min_covered": [80],
            "max_covered": [90],
            "min_pct_covered": [0.8],
            "max_pct_covered": [0.9],
        }
    ).to_csv(eagle_dir / "coverage_history.csv", index=False)
    pd.DataFrame(
        {
            "fema": [4],
            "year": [2018],
            "success_rate": [90],
            "percent_enabled": [90],
            "spatial_precision": [90],
            "cust_coverage": [90],
            "DQI": [90],
        }
    ).to_csv(eagle_dir / "DQI.csv", index=False)
    pd.DataFrame(
        {
            "County_FIPS": ["01003", "Grand Total"],
            "Customers": [100, 100],
        }
    ).to_csv(eagle_dir / "MCC.csv", index=False)
    pd.DataFrame(
        {
            "BEGIN_DATE_TIME": ["01-JAN-18 00:00:00"],
            "END_DATE_TIME": ["01-JAN-18 01:00:00"],
            "STATE": ["ALABAMA"],
            "CZ_TYPE": ["C"],
            "CZ_FIPS": [1],
            "CZ_TIMEZONE": ["CST-6"],
            "EVENT_TYPE": ["Flood"],
            "EVENT_ID": [1],
            "EPISODE_ID": [2],
        }
    ).to_csv(
        noaa_dir / "StormEvents_details-ftp_v1.0_d2018_c1.csv",
        index=False,
    )
    county_path = tmp_path / "counties.geojson"
    gpd.GeoDataFrame(
        {
            "GEOID": ["01003"],
            "geometry": [box(-88, 30, -87, 31)],
        },
        crs="EPSG:4269",
    ).to_file(county_path)

    report = build_preflight(
        data_dir=data_dir,
        model_dir=tmp_path / "model",
        county_file=county_path,
        start_year=2018,
        end_year=2018,
        min_state_coverage=0.80,
        min_dqi=70,
        chunk_size=1,
    )

    eagle_support = report["external_inputs"]["eaglei"][
        "boundary_support"
    ]
    noaa_support = report["external_inputs"]["noaa"][
        "boundary_support"
    ]
    customer_support = report["external_inputs"]["eaglei"][
        "modeled_customer_support"
    ]
    assert eagle_support["missing_from_boundary"] == ["01001"]
    assert noaa_support["missing_from_boundary"] == ["01001"]
    assert customer_support["missing_from_support"] == ["01001"]
    assert customer_support["readiness_effect"] == (
        "diagnostic_only_sensitivity_denominator"
    )
    assert noaa_support["readiness_effect"] == "diagnostic_only"
    assert report["external_inputs"]["noaa"]["ready"]
    assert not report["readiness"]["stage1"]
    assert not report["readiness"]["stage2"]
