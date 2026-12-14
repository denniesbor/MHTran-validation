# tests/test_validation_core.py
# Role: verify the shared validation methodology contract
# Author: Dennies Bor
# Description: tests outage semantics, coverage, UTC attribution,
#              exposure support, inference, and reproducible output.

from __future__ import annotations

import subprocess
from datetime import datetime
from datetime import timezone

import numpy as np
import pandas as pd
import pytest

from scripts.validation_core import aggregate_quality_controlled_outcomes
from scripts.validation_core import association_statistics
from scripts.validation_core import atomic_write_csv
from scripts.validation_core import atomic_write_json
from scripts.validation_core import attach_quality_controls
from scripts.validation_core import attribute_outage_observations
from scripts.validation_core import benjamini_hochberg
from scripts.validation_core import blocked_permutation_spearman
from scripts.validation_core import build_composite_exposure
from scripts.validation_core import hotspot_comparison
from scripts.validation_core import load_coverage_history
from scripts.validation_core import load_dqi
from scripts.validation_core import load_modeled_customers
from scripts.validation_core import morans_i
from scripts.validation_core import noaa_local_standard_to_utc
from scripts.validation_core import normalize_eaglei_frame
from scripts.validation_core import prepare_noaa_events
from scripts.validation_core import restrict_events_to_observation_interval
from scripts.validation_core import repository_source_state
from scripts.validation_core import run_manifest
from scripts.validation_core import select_eaglei_files
from scripts.validation_core import summarize_county_exposure
from scripts.validation_core import summarize_eaglei_observations


def test_requires_continuous_declared_eaglei_years(tmp_path) -> None:
    for year in (2018, 2020):
        (tmp_path / f"eaglei_outages_{year}.csv").touch()

    with pytest.raises(FileNotFoundError, match=r"missing \[2019\]"):
        select_eaglei_files(tmp_path, 2018, 2020)


def test_normalizes_positive_eaglei_snapshots_as_utc() -> None:
    source = pd.DataFrame(
        {
            "fips_code": ["1001", "1001", "1003"],
            "run_start_time": [
                "2018-01-01 00:00",
                "2018-01-01 00:15",
                "invalid",
            ],
            "sum": [12, 0, 3],
        }
    )

    normalized = normalize_eaglei_frame(source, 2018)
    summary = summarize_eaglei_observations(normalized)

    assert normalized["GEOID"].tolist() == ["01001"]
    assert str(normalized["run_start_time_utc"].dtype) == "datetime64[ns, UTC]"
    assert summary.loc[0, "positive_outage_observation_count"] == 1
    assert summary.loc[0, "customer_outage_sample_sum"] == 12
    assert "outage_frequency" not in summary
    assert "outage_severity" not in summary


def test_rejects_conflicting_duplicate_eaglei_snapshots() -> None:
    source = pd.DataFrame(
        {
            "fips_code": ["01001", "01001"],
            "run_start_time": ["2018-01-01 00:00"] * 2,
            "customers_out": [5, 6],
        }
    )

    with pytest.raises(ValueError, match="conflicting EAGLE-I"):
        normalize_eaglei_frame(source, 2018)


def test_loads_official_eaglei_supplement_schemas(tmp_path) -> None:
    coverage_path = tmp_path / "coverage_history.csv"
    coverage_path.write_text(
        "year,state,total_customers,min_covered,max_covered,"
        "min_pct_covered,max_pct_covered\n"
        "1/1/18,AL,100,80,90,0.8,0.9\n",
        encoding="utf-8",
    )
    dqi_path = tmp_path / "DQI.csv"
    dqi_path.write_text(
        "fema,year,success_rate,percent_enabled,spatial_precision,"
        "cust_coverage,max_covered,total_customers,DQI\n"
        "4,2018,90,91,75,80,80,100,70\n",
        encoding="utf-8",
    )
    mcc_path = tmp_path / "MCC.csv"
    mcc_path.write_text(
        "\ufeffCounty_FIPS,Customers\n1001,25\nGrand Total,25\n",
        encoding="utf-8",
    )

    coverage = load_coverage_history(coverage_path)
    dqi = load_dqi(dqi_path)
    customers = load_modeled_customers(mcc_path)

    assert coverage.loc[0, "year"] == 2018
    assert dqi.loc[0, "dqi"] == 70
    assert customers.loc[0, "GEOID"] == "01001"
    assert len(customers) == 1


def test_coverage_history_requires_declared_short_date_format(tmp_path) -> None:
    path = tmp_path / "coverage_history.csv"
    path.write_text(
        "year,state,total_customers,min_covered,max_covered,"
        "min_pct_covered,max_pct_covered\n"
        "2018-01-01,AL,100,80,90,0.8,0.9\n",
        encoding="utf-8",
    )

    with pytest.raises(ValueError):
        load_coverage_history(path)


def test_modeled_customers_rejects_non_county_labels(tmp_path) -> None:
    path = tmp_path / "MCC.csv"
    path.write_text(
        "County_FIPS,Customers\n1001,25\nSubtotal,25\n",
        encoding="utf-8",
    )

    with pytest.raises(ValueError, match="invalid county identifiers"):
        load_modeled_customers(path)


def test_modeled_customers_rejects_multiple_grand_totals(tmp_path) -> None:
    path = tmp_path / "MCC.csv"
    path.write_text(
        "County_FIPS,Customers\n"
        "Grand Total,25\nGrand Total,25\n",
        encoding="utf-8",
    )

    with pytest.raises(ValueError, match="more than one Grand Total"):
        load_modeled_customers(path)


def test_quality_controls_keep_unavailable_rows_missing() -> None:
    outcomes = pd.DataFrame(
        {
            "GEOID": ["01001", "01001"],
            "year": [2018, 2019],
            "positive_outage_observation_count": [4, 8],
            "customer_outage_sample_sum": [100, 200],
        }
    )
    coverage = pd.DataFrame(
        {
            "state": ["AL"],
            "year": [2018],
            "min_pct_covered": [0.8],
        }
    )
    dqi = pd.DataFrame(
        {
            "fema": [4],
            "year": [2018],
            "dqi": [75.0],
        }
    )
    customers = pd.DataFrame(
        {
            "GEOID": ["01001"],
            "modeled_customers_2022": [1000],
        }
    )

    controlled = attach_quality_controls(
        outcomes,
        coverage,
        dqi,
        customers,
        min_state_coverage=0.75,
        min_dqi=70,
    )

    assert controlled["quality_eligible"].tolist() == [True, False]
    assert controlled.loc[0, "recorded_customer_outage_hours"] == 25
    assert pd.isna(controlled.loc[1, "recorded_customer_outage_hours"])
    aggregated = aggregate_quality_controlled_outcomes(
        controlled,
        required_years=[2018, 2019],
    )
    assert aggregated.empty


def test_missing_mcc_keeps_primary_outcomes_without_normalized_values() -> None:
    outcomes = pd.DataFrame(
        {
            "GEOID": ["01001", "01001"],
            "year": [2018, 2019],
            "positive_outage_observation_count": [4, 8],
            "customer_outage_sample_sum": [100, 200],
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
            "dqi": [75.0, 75.0],
        }
    )
    customers = pd.DataFrame(
        columns=["GEOID", "modeled_customers_2022"]
    )

    controlled = attach_quality_controls(
        outcomes,
        coverage,
        dqi,
        customers,
        min_state_coverage=0.75,
        min_dqi=70,
    )
    aggregated = aggregate_quality_controlled_outcomes(
        controlled,
        required_years=[2018, 2019],
    )

    assert controlled["quality_eligible"].all()
    assert not controlled["customer_normalization_eligible"].any()
    assert aggregated.loc[0, "positive_outage_observation_count"] == 12
    assert aggregated.loc[0, "customer_outage_sample_sum"] == 300
    assert pd.isna(aggregated.loc[0, "covered_customer_years_lower"])
    assert pd.isna(
        aggregated.loc[
            0,
            "positive_observations_per_1000_covered_customer_years",
        ]
    )


def test_converts_noaa_local_standard_time_to_utc_across_boundary() -> None:
    values = pd.Series(
        ["01-JAN-18 23:30:00"] * 4
    )
    zones = pd.Series(["EST-5", "CST-6", "MST-7", "PST-8"])

    converted = noaa_local_standard_to_utc(values, zones)

    assert converted.iloc[0] == pd.Timestamp("2018-01-02 04:30:00+00:00")
    assert converted.iloc[1] == pd.Timestamp("2018-01-02 05:30:00+00:00")
    assert converted.iloc[2] == pd.Timestamp("2018-01-02 06:30:00+00:00")
    assert converted.iloc[3] == pd.Timestamp("2018-01-02 07:30:00+00:00")


def test_marks_unsupported_noaa_timezone_as_unavailable() -> None:
    converted = noaa_local_standard_to_utc(
        pd.Series(["01-JAN-18 23:30:00"]),
        pd.Series(["UNKNOWN"]),
    )

    assert pd.isna(converted.iloc[0])


def _noaa_source() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "BEGIN_DATE_TIME": [
                "01-JAN-18 00:00:00",
                "01-JAN-18 00:00:00",
            ],
            "END_DATE_TIME": [
                "01-JAN-18 01:00:00",
                "01-JAN-18 02:00:00",
            ],
            "STATE": ["ALABAMA", "ALABAMA"],
            "CZ_TYPE": ["C", "Z"],
            "CZ_FIPS": [1, 1],
            "CZ_TIMEZONE": ["CST-6", "CST-6"],
            "EVENT_TYPE": ["Flood", "Flood"],
            "EVENT_ID": [10, 11],
            "EPISODE_ID": [20, 21],
        }
    )


def test_prepares_noaa_events_without_discarding_zones_or_ids() -> None:
    events = prepare_noaa_events(
        _noaa_source(),
        ["Flood"],
        valid_county_geoids={"01001"},
    )

    assert events["EVENT_ID"].tolist() == [10, 11]
    assert events["EPISODE_ID"].tolist() == [20, 21]
    assert events.loc[0, "GEOID"] == "01001"
    assert events.loc[0, "attribution_eligible"]
    assert not events.loc[1, "attribution_eligible"]
    assert (
        events.loc[1, "exclusion_reason"]
        == "zone_requires_geographic_crosswalk"
    )


def test_reversed_noaa_interval_is_retained_as_ineligible() -> None:
    source = _noaa_source().iloc[[0]].copy()
    source["BEGIN_DATE_TIME"] = "01-JAN-18 02:00:00"
    source["END_DATE_TIME"] = "01-JAN-18 01:00:00"

    event = prepare_noaa_events(
        source,
        ["Flood"],
        valid_county_geoids={"01001"},
    ).iloc[0]

    assert not event["attribution_eligible"]
    assert event["exclusion_reason"] == "event_end_before_start"


def test_restricts_and_attributes_events_inclusive_of_window_boundary() -> None:
    events = prepare_noaa_events(
        _noaa_source().iloc[[0]],
        ["Flood"],
        valid_county_geoids={"01001"},
    )
    events = pd.concat([events, events.assign(EVENT_ID=12)], ignore_index=True)
    start = pd.Timestamp("2018-01-01 06:00:00+00:00")
    end = pd.Timestamp("2018-01-01 08:00:00+00:00")
    events = restrict_events_to_observation_interval(
        events,
        start,
        end,
        window_hours=1,
    )
    observations = pd.DataFrame(
        {
            "GEOID": ["01001", "01001"],
            "run_start_time_utc": [
                pd.Timestamp("2018-01-01 07:30:00+00:00"),
                pd.Timestamp("2018-01-01 08:00:00+00:00"),
            ],
            "customers_out": [5, 7],
            "year": [2018, 2018],
        }
    )

    matched, event_ids, episode_ids = attribute_outage_observations(
        observations,
        events,
        window_hours=1,
    )

    assert matched["customers_out"].tolist() == [5, 7]
    assert matched["concurrent_event_count"].tolist() == [2, 2]
    assert event_ids == {10, 12}
    assert episode_ids == {20}


def test_excludes_noaa_identifier_absent_from_census_boundary() -> None:
    source = _noaa_source().iloc[[0]].copy()
    source["STATE"] = "ALASKA"
    source["CZ_FIPS"] = 18

    event = prepare_noaa_events(
        source,
        ["Flood"],
        valid_county_geoids={"02016"},
    ).iloc[0]

    assert event["GEOID"] == "02018"
    assert not event["census_county_identifier"]
    assert not event["attribution_eligible"]
    assert event["exclusion_reason"] == "non_census_county_identifier"


def test_county_exposure_reports_valid_support() -> None:
    source = pd.DataFrame(
        {
            "GEOID": ["01001", "01001", "01003"],
            "exposure": [1.0, np.nan, 4.0],
        }
    )

    result = summarize_county_exposure(source, "exposure")

    first = result.set_index("GEOID").loc["01001"]
    assert first["substation_count"] == 2
    assert first["valid_substation_count"] == 1
    assert first["valid_substation_fraction"] == 0.5
    assert first["max_exposure"] == 1
    assert first["mean_exposure"] == 1


def test_composite_primary_requires_complete_hazard_support() -> None:
    first = pd.DataFrame(
        {
            "GEOID": ["01001", "01003"],
            "max_exposure": [1.0, 2.0],
        }
    )
    second = pd.DataFrame(
        {
            "GEOID": ["01001"],
            "max_exposure": [3.0],
        }
    )

    primary = build_composite_exposure({"a": first, "b": second})
    sensitivity = build_composite_exposure(
        {"a": first, "b": second},
        minimum_hazard_count=1,
    )
    mean_sensitivity = build_composite_exposure(
        {
            "a": first.rename(columns={"max_exposure": "mean_exposure"}),
            "b": second.rename(columns={"max_exposure": "mean_exposure"}),
        },
        exposure_column="mean_exposure",
    )

    primary = primary.set_index("GEOID")
    sensitivity = sensitivity.set_index("GEOID")
    assert primary.loc["01001", "composite_eligible"]
    assert not primary.loc["01003", "composite_eligible"]
    assert pd.isna(primary.loc["01003", "multi_hazard_score"])
    assert sensitivity.loc["01003", "composite_eligible"]
    assert mean_sensitivity["composite_eligible"].sum() == 1


def test_composite_ranks_preserve_numeric_ties_and_missing_values() -> None:
    table = pd.DataFrame(
        {
            "GEOID": ["01001", "01003", "01005", "01007"],
            "mean_exposure": [0.2, 0.2 + 1e-16, 0.9, float("nan")],
        }
    )

    composite = build_composite_exposure(
        {"fzg": table}, exposure_column="mean_exposure"
    )

    assert composite["fzg_exposure_rank"].iloc[:3].tolist() == [0.5, 0.5, 1.0]
    assert pd.isna(composite.loc[3, "multi_hazard_score"])
    assert composite["hazard_count"].tolist() == [1, 1, 1, 0]


def test_benjamini_hochberg_is_monotone_in_rank_order() -> None:
    adjusted = benjamini_hochberg([0.01, 0.04, 0.03, 0.002])

    assert adjusted.tolist() == pytest.approx([0.02, 0.04, 0.04, 0.008])


def test_blocked_permutation_is_reproducible() -> None:
    first = blocked_permutation_spearman(
        [1, 2, 3, 4, 5, 6],
        [1, 2, 3, 6, 5, 4],
        ["a", "a", "a", "b", "b", "b"],
        permutations=49,
        seed=4,
    )
    second = blocked_permutation_spearman(
        [1, 2, 3, 4, 5, 6],
        [1, 2, 3, 6, 5, 4],
        ["a", "a", "a", "b", "b", "b"],
        permutations=49,
        seed=4,
    )

    assert first == second
    assert 0 < first[1] <= 1


def test_constant_spearman_is_reported_as_unavailable() -> None:
    statistic, p_value = blocked_permutation_spearman(
        [1, 1, 1],
        [1, 2, 3],
        ["a", "a", "a"],
        permutations=9,
    )

    assert np.isnan(statistic)
    assert np.isnan(p_value)


def test_constant_modeled_value_has_explicit_analysis_status() -> None:
    frame = pd.DataFrame(
        {
            "modeled": [1.0, 1.0, 1.0],
            "observed": [1.0, 2.0, 3.0],
            "state": ["a", "a", "b"],
        }
    )

    result = association_statistics(
        frame,
        "modeled",
        "observed",
        "state",
        permutations=9,
        seed=3,
    )

    assert result["analysis_status"] == "unevaluable_constant_modeled_value"
    assert np.isnan(result["spearman_rho"])


def test_spearman_treats_float_noise_as_a_tie() -> None:
    exact = blocked_permutation_spearman(
        [3.69, 3.69, 1.0, 0.0],
        [4.0, 3.0, 2.0, 1.0],
        ["a", "a", "b", "b"],
        permutations=19,
        seed=3,
    )
    noisy = blocked_permutation_spearman(
        [3.69, 3.6899999999999995, 1.0, 0.0],
        [4.0, 3.0, 2.0, 1.0],
        ["a", "a", "b", "b"],
        permutations=19,
        seed=3,
    )

    assert noisy == pytest.approx(exact)


def test_hotspots_include_ties_and_report_null_baseline() -> None:
    frame = pd.DataFrame(
        {
            "GEOID": ["1", "2", "3", "4"],
            "modeled": [9, 9, 1, 0],
            "observed": [8, 8, 8, 0],
        }
    )

    result = hotspot_comparison(
        frame,
        "modeled",
        "observed",
        fraction=0.25,
    )

    assert result["nominal_hotspot_count"] == 1
    assert result["modeled_hotspot_count_with_ties"] == 2
    assert result["observed_hotspot_count_with_ties"] == 3
    assert result["overlap_count"] == 2
    assert result["null_expected_overlap"] == 1.5
    assert result["analysis_status"] == "evaluated"


def test_hotspots_treat_float_noise_as_a_tie() -> None:
    frame = pd.DataFrame(
        {
            "GEOID": ["1", "2", "3"],
            "modeled": [3.69, 3.6899999999999995, 1.0],
            "observed": [3.0, 2.0, 1.0],
        }
    )

    result = hotspot_comparison(
        frame,
        "modeled",
        "observed",
        fraction=0.25,
    )

    assert result["nominal_hotspot_count"] == 1
    assert result["modeled_hotspot_count_with_ties"] == 2


def test_morans_i_reports_permutation_probability() -> None:
    value, p_value = morans_i(
        [1.0, 2.0, 3.0, 4.0],
        {
            0: [1],
            1: [0, 2],
            2: [1, 3],
            3: [2],
        },
        permutations=49,
        seed=2,
    )

    assert np.isfinite(value)
    assert 0 < p_value <= 1


def test_moran_permutation_ties_are_invariant_to_rescaling() -> None:
    values = np.random.default_rng(0).normal(size=7)
    neighbors = {0: [2, 1], 1: [0], 2: [0], 3: [], 4: [5], 5: [4], 6: []}
    expected = morans_i(values, neighbors, permutations=999, seed=20240803)

    for scale, offset in [(10.0, 0.0), (0.1, 0.0), (-1.0, 2.0)]:
        actual = morans_i(
            values * scale + offset,
            neighbors,
            permutations=999,
            seed=20240803,
        )
        assert actual[0] == pytest.approx(expected[0], abs=1e-12)
        assert actual[1] == expected[1]


def test_constant_morans_i_is_reported_as_unavailable() -> None:
    value, p_value = morans_i(
        [1.0, 1.0],
        {0: [1], 1: [0]},
        permutations=9,
    )

    assert np.isnan(value)
    assert np.isnan(p_value)


def test_atomic_outputs_and_manifest_record_checksums(tmp_path) -> None:
    input_path = tmp_path / "input.txt"
    input_path.write_text("source\n", encoding="utf-8")
    csv_path = tmp_path / "result.csv"
    json_path = tmp_path / "summary.json"
    atomic_write_csv(pd.DataFrame({"value": [1]}), csv_path)
    atomic_write_json({"status": "complete"}, json_path)

    manifest = run_manifest(
        stage="stage1",
        configuration={"start_year": 2018},
        inputs=[input_path],
        outputs=[csv_path, json_path],
        contract_identity={"model_output_bundle_sha256": "a" * 64},
        consumer_state={
            "repository": "MHTran-validation",
            "git_commit": "b" * 40,
            "git_dirty": True,
            "source_changes_sha256": "c" * 64,
        },
        started_at=datetime(2024, 1, 1, tzinfo=timezone.utc),
        coverage_summary={"eligible_counties": 1},
        exclusions={"unavailable_counties": 0},
    )

    assert manifest["inputs"][str(input_path)]["size_bytes"] == 7
    assert len(manifest["outputs"][str(csv_path)]["sha256"]) == 64
    assert manifest["manifest_schema_version"] == "1.1.0"
    assert manifest["consumer_state"]["repository"] == "MHTran-validation"
    assert manifest["runtime"]["python_version"]
    assert manifest["runtime"]["package_versions"]["pandas"]


def test_repository_source_state_fingerprints_tracked_and_untracked_code(
    tmp_path,
) -> None:
    subprocess.run(["git", "init", "-q"], cwd=tmp_path, check=True)
    source_path = tmp_path / "analysis.py"
    source_path.write_text("VALUE = 1\n", encoding="utf-8")
    subprocess.run(["git", "add", "analysis.py"], cwd=tmp_path, check=True)
    subprocess.run(
        [
            "git",
            "-c",
            "user.email=test@example.invalid",
            "-c",
            "user.name=Validation Test",
            "commit",
            "-qm",
            "initial",
        ],
        cwd=tmp_path,
        check=True,
    )

    clean = repository_source_state(tmp_path, "test-repository")
    source_path.write_text("VALUE = 2\n", encoding="utf-8")
    untracked_path = tmp_path / "additional.py"
    untracked_path.write_text("VALUE = 3\n", encoding="utf-8")
    dirty = repository_source_state(tmp_path, "test-repository")
    untracked_path.write_text("VALUE = 4\n", encoding="utf-8")
    revised = repository_source_state(tmp_path, "test-repository")

    assert clean["repository"] == "test-repository"
    assert len(clean["git_commit"]) == 40
    assert not clean["git_dirty"]
    assert dirty["git_dirty"]
    assert dirty["source_changes_sha256"] != clean["source_changes_sha256"]
    assert revised["source_changes_sha256"] != dirty["source_changes_sha256"]


def test_repository_source_state_requires_git_repository(tmp_path) -> None:
    with pytest.raises(RuntimeError, match="cannot record test source state"):
        repository_source_state(tmp_path, "test")
