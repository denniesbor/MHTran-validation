# scripts/stage2_validation.py
# Role: run hazard-attributed validation against NOAA Storm Events
# Author: Dennies Bor
# Description: converts NOAA local standard time to UTC, preserves event
#              identity and geography exclusions, and tests window sensitivity.

from __future__ import annotations

import argparse
from datetime import datetime
from datetime import timezone
from pathlib import Path

import pandas as pd

from validation_contract import CONTRACT_FILENAME
from validation_contract import load_validation_hazards
from validation_contract import validation_artifact_path
from validation_core import EXPOSURE_SUMMARY_ROLES
from validation_core import NOAA_OPTIONAL_FIELDS
from validation_core import NOAA_REQUIRED_FIELDS
from validation_core import NUMERIC_TIE_ATOL
from validation_core import NUMERIC_TIE_RTOL
from validation_core import OFFICIAL_QUALITY_YEARS
from validation_core import aggregate_quality_controlled_outcomes
from validation_core import association_statistics
from validation_core import atomic_write_csv
from validation_core import atomic_write_json
from validation_core import attach_quality_controls
from validation_core import attribute_outage_observations
from validation_core import benjamini_hochberg
from validation_core import declared_observation_interval
from validation_core import hotspot_comparison
from validation_core import iter_eaglei_chunks
from validation_core import load_coverage_history
from validation_core import load_dqi
from validation_core import load_modeled_customers
from validation_core import prepare_noaa_events
from validation_core import restrict_events_to_observation_interval
from validation_core import repository_source_state
from validation_core import run_manifest
from validation_core import select_eaglei_files
from validation_core import select_noaa_files
from validation_core import summarize_eaglei_observations
from validation_core import validate_noaa_file_schema
from validation_geography import contract_identity
from validation_geography import county_exposure
from validation_geography import load_counties

ATTRIBUTION = {
    "flood": {
        "primary_events": ("Flood", "Flash Flood"),
        "review_events": ("Heavy Rain",),
        "windows": (0, 24, 48),
        "primary_window": 24,
        "reporting_scope": (
            "Flood and Flash Flood are primary. Heavy Rain is an "
            "opt-in sensitivity because the MHTran predictor is river flood."
        ),
    },
    "hail": {
        "primary_events": ("Hail",),
        "review_events": (),
        "windows": (0, 24, 48),
        "primary_window": 24,
        "reporting_scope": "NOAA damaging or reported hail events.",
    },
    "landslide": {
        "primary_events": ("Debris Flow",),
        "review_events": (),
        "windows": (0, 48, 96),
        "primary_window": 48,
        "reporting_scope": (
            "Reporting-limited NOAA Debris Flow records, not a complete "
            "landslide occurrence inventory."
        ),
    },
    "lightning": {
        "primary_events": ("Lightning",),
        "review_events": (),
        "windows": (0, 24, 48),
        "primary_window": 24,
        "reporting_scope": (
            "Reporting-limited damaging, injury, or fatality events, "
            "not all lightning flashes."
        ),
    },
    "tornado": {
        "primary_events": ("Tornado",),
        "review_events": (),
        "windows": (0, 24, 48),
        "primary_window": 24,
        "reporting_scope": "NOAA reported tornado events.",
    },
}
PRIMARY_OUTCOMES = (
    "positive_outage_observation_count",
    "customer_outage_sample_sum",
    "positive_observations_per_1000_covered_customer_years",
    "recorded_customer_outage_hours_per_covered_customer_year",
)
OUTCOME_ROLES = {
    "positive_outage_observation_count": "primary_observation_metric",
    "customer_outage_sample_sum": "secondary_sample_burden_metric",
    "positive_observations_per_1000_covered_customer_years": (
        "coverage_customer_normalization_sensitivity"
    ),
    "recorded_customer_outage_hours_per_covered_customer_year": (
        "coverage_customer_normalization_sensitivity"
    ),
}
PROJECT_ROOT = Path(__file__).resolve().parents[1]


def parse_arguments() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Validate MHTran exposure against EAGLE-I observations "
            "attributed to NOAA Storm Events in UTC."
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
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("results/generated/stage2"),
    )
    parser.add_argument("--start-year", type=int, default=2018)
    parser.add_argument("--end-year", type=int, default=2022)
    parser.add_argument(
        "--hazard",
        action="append",
        help="Stage 2 hazard ID. Repeat as needed. Default is every hazard.",
    )
    parser.add_argument(
        "--window-hours",
        action="append",
        help=(
            "Override sensitivity windows as HAZARD=HOURS,HOURS. "
            "Repeat for multiple hazards."
        ),
    )
    parser.add_argument(
        "--include-heavy-rain",
        action="store_true",
        help="Include Heavy Rain in the flood sensitivity analysis.",
    )
    parser.add_argument(
        "--min-state-coverage",
        type=float,
        default=0.80,
        help="Approved minimum state coverage default is 0.80.",
    )
    parser.add_argument(
        "--min-dqi",
        type=float,
        default=70.0,
        help="Approved minimum FEMA-region DQI default is 70.",
    )
    parser.add_argument("--permutations", type=int, default=999)
    parser.add_argument("--seed", type=int, default=20240802)
    parser.add_argument("--chunk-size", type=int, default=500_000)
    parser.add_argument("--hotspot-fraction", type=float, default=0.05)
    return parser.parse_args()


def validate_year_support(start_year: int, end_year: int) -> list[int]:
    years = list(range(start_year, end_year + 1))
    unsupported = sorted(set(years) - OFFICIAL_QUALITY_YEARS)
    if unsupported:
        raise ValueError(
            "quality-controlled validation is limited to official "
            f"EAGLE-I coverage and DQI years 2018-2022, got {unsupported}"
        )
    return years


def resolve_windows(
    selected_hazards: list[str],
    overrides: list[str] | None,
) -> dict[str, tuple[int, ...]]:
    windows = {
        hazard: tuple(ATTRIBUTION[hazard]["windows"])
        for hazard in selected_hazards
    }
    for override in overrides or []:
        try:
            hazard, values = override.split("=", maxsplit=1)
            parsed = tuple(
                sorted({int(value) for value in values.split(",")})
            )
        except ValueError as error:
            raise ValueError(
                f"invalid window override '{override}'"
            ) from error
        if hazard not in windows:
            raise ValueError(f"window override has unknown hazard '{hazard}'")
        if not parsed or min(parsed) < 0:
            raise ValueError("attribution windows must be nonnegative")
        windows[hazard] = parsed
    return windows


def load_noaa_details(paths: list[Path]) -> pd.DataFrame:
    frames = []
    for path in paths:
        header = validate_noaa_file_schema(path)
        frames.append(
            pd.read_csv(
                path,
                usecols=sorted(
                    NOAA_REQUIRED_FIELDS
                    | (NOAA_OPTIONAL_FIELDS & header)
                ),
                encoding="latin-1",
                low_memory=False,
            )
        )
    return pd.concat(frames, ignore_index=True)


def combine_summaries(parts: list[pd.DataFrame]) -> pd.DataFrame:
    if not parts:
        return pd.DataFrame(
            columns=[
                "GEOID",
                "year",
                "positive_outage_observation_count",
                "customer_outage_sample_sum",
                "first_positive_observation_utc",
                "last_positive_observation_utc",
                "concurrent_attributed_observation_count",
            ]
        )
    combined = pd.concat(parts, ignore_index=True)
    return (
        combined.groupby(["GEOID", "year"], as_index=False)
        .agg(
            positive_outage_observation_count=(
                "positive_outage_observation_count",
                "sum",
            ),
            customer_outage_sample_sum=(
                "customer_outage_sample_sum",
                "sum",
            ),
            first_positive_observation_utc=(
                "first_positive_observation_utc",
                "min",
            ),
            last_positive_observation_utc=(
                "last_positive_observation_utc",
                "max",
            ),
            concurrent_attributed_observation_count=(
                "concurrent_attributed_observation_count",
                "sum",
            ),
        )
    )


def summarize_matched(matched: pd.DataFrame) -> pd.DataFrame:
    summary = summarize_eaglei_observations(matched)
    concurrent = (
        matched.assign(
            concurrent=matched["concurrent_event_count"].gt(1).astype(int)
        )
        .groupby(["GEOID", "year"], as_index=False)["concurrent"]
        .sum()
        .rename(
            columns={
                "concurrent": "concurrent_attributed_observation_count"
            }
        )
    )
    return summary.merge(
        concurrent,
        on=["GEOID", "year"],
        how="left",
        validate="one_to_one",
    )


def complete_support_rows(
    controlled_overall: pd.DataFrame,
    years: list[int],
) -> pd.DataFrame:
    eligible = controlled_overall[
        controlled_overall["quality_eligible"]
    ].copy()
    year_sets = eligible.groupby("GEOID")["year"].agg(
        lambda values: set(values)
    )
    complete = year_sets[
        year_sets.map(lambda values: values == set(years))
    ].index
    return eligible[
        eligible["GEOID"].isin(complete)
    ][["GEOID", "year"]]


def controlled_attributed_outcomes(
    attributed: pd.DataFrame,
    support_rows: pd.DataFrame,
    coverage: pd.DataFrame,
    dqi: pd.DataFrame,
    customers: pd.DataFrame,
    min_state_coverage: float,
    min_dqi: float,
    years: list[int],
) -> tuple[pd.DataFrame, pd.DataFrame]:
    supported = support_rows.merge(
        attributed,
        on=["GEOID", "year"],
        how="left",
        validate="one_to_one",
    )
    for column in (
        "positive_outage_observation_count",
        "customer_outage_sample_sum",
        "concurrent_attributed_observation_count",
    ):
        supported[column] = supported[column].fillna(0)
    controlled = attach_quality_controls(
        supported,
        coverage,
        dqi,
        customers,
        min_state_coverage=min_state_coverage,
        min_dqi=min_dqi,
    )
    aggregated = aggregate_quality_controlled_outcomes(
        controlled,
        required_years=years,
    )
    concurrent = (
        controlled.groupby("GEOID", as_index=False)[
            "concurrent_attributed_observation_count"
        ]
        .sum()
    )
    return (
        aggregated.merge(
            concurrent,
            on="GEOID",
            how="left",
            validate="one_to_one",
        ),
        controlled,
    )


def evaluate(
    exposure: pd.DataFrame,
    outcomes: pd.DataFrame,
    hazard_name: str,
    window_hours: int,
    permutations: int,
    seed: int,
    hotspot_fraction: float,
) -> tuple[list[dict[str, object]], list[dict[str, object]]]:
    validation = exposure.merge(
        outcomes,
        on="GEOID",
        how="inner",
        validate="one_to_one",
    )
    validation["STATEFP"] = validation["GEOID"].str[:2]
    correlations = []
    hotspots = []
    for exposure_column, exposure_role in EXPOSURE_SUMMARY_ROLES.items():
        for outcome_column in PRIMARY_OUTCOMES:
            statistics = association_statistics(
                validation,
                exposure_column,
                outcome_column,
                "STATEFP",
                permutations=permutations,
                seed=seed,
            )
            identity = {
                "hazard": hazard_name,
                "window_hours": window_hours,
                "is_primary_window": (
                    window_hours
                    == ATTRIBUTION[hazard_name]["primary_window"]
                ),
                "exposure_summary": exposure_column,
                "exposure_role": exposure_role,
                "outcome": outcome_column,
                "outcome_role": OUTCOME_ROLES[outcome_column],
            }
            correlations.append({**identity, **statistics})
            hotspots.append(
                {
                    **identity,
                    "hotspot_fraction": hotspot_fraction,
                    **hotspot_comparison(
                        validation,
                        exposure_column,
                        outcome_column,
                        fraction=hotspot_fraction,
                    ),
                }
            )
    return correlations, hotspots


def main() -> None:
    arguments = parse_arguments()
    started_at = datetime.now(timezone.utc)
    years = validate_year_support(
        arguments.start_year,
        arguments.end_year,
    )
    eagle_dir = arguments.data_dir / "eaglei_outages"
    noaa_dir = arguments.data_dir / "NOAA storms data"
    coverage_path = eagle_dir / "coverage_history.csv"
    dqi_path = eagle_dir / "DQI.csv"
    customers_path = eagle_dir / "MCC.csv"
    supplemental_paths = [coverage_path, dqi_path, customers_path]
    missing_supplements = [
        path for path in supplemental_paths if not path.is_file()
    ]
    if missing_supplements:
        raise FileNotFoundError(
            f"EAGLE-I supplementary files missing: {missing_supplements}"
        )

    model_hazards = load_validation_hazards(arguments.model_dir)
    selected_hazards = arguments.hazard or list(ATTRIBUTION)
    unknown = sorted(
        set(selected_hazards)
        - (set(ATTRIBUTION) & set(model_hazards))
    )
    if unknown:
        raise ValueError(f"unknown Stage 2 hazards: {unknown}")
    windows = resolve_windows(
        selected_hazards,
        arguments.window_hours,
    )
    eagle_files = select_eaglei_files(
        eagle_dir,
        arguments.start_year,
        arguments.end_year,
    )
    noaa_files = select_noaa_files(
        noaa_dir,
        arguments.start_year,
        arguments.end_year,
    )
    noaa_source = load_noaa_details(noaa_files)
    counties = load_counties(arguments.county_file)
    boundary_geoids = set(counties["GEOID"])
    observation_start, observation_end = declared_observation_interval(
        arguments.start_year,
        arguments.end_year,
    )

    event_tables = {}
    analysis_events = {}
    for hazard_name in selected_hazards:
        config = ATTRIBUTION[hazard_name]
        event_types = [
            *config["primary_events"],
            *config["review_events"],
        ]
        prepared = prepare_noaa_events(
            noaa_source,
            event_types,
            valid_county_geoids=boundary_geoids,
        )
        prepared.insert(0, "validation_hazard", hazard_name)
        prepared["category_role"] = "primary"
        prepared.loc[
            prepared["EVENT_TYPE"].isin(config["review_events"]),
            "category_role",
        ] = "review_sensitivity"
        prepared["included_in_attribution"] = (
            prepared["category_role"].eq("primary")
            | arguments.include_heavy_rain
        )
        prepared["reporting_scope"] = config["reporting_scope"]
        event_tables[hazard_name] = prepared
        included = prepared[prepared["included_in_attribution"]]
        for window_hours in windows[hazard_name]:
            analysis_events[(hazard_name, window_hours)] = (
                restrict_events_to_observation_interval(
                    included,
                    observation_start,
                    observation_end,
                    window_hours=window_hours,
                )
            )

    overall_parts = []
    attributed_parts = {
        key: []
        for key in analysis_events
    }
    matched_event_ids = {
        key: set()
        for key in analysis_events
    }
    matched_episode_ids = {
        key: set()
        for key in analysis_events
    }
    for chunk in iter_eaglei_chunks(
        eagle_files,
        chunksize=arguments.chunk_size,
    ):
        if chunk.empty:
            continue
        overall_parts.append(summarize_eaglei_observations(chunk))
        for key, events in analysis_events.items():
            hazard_name, window_hours = key
            matched, event_ids, episode_ids = (
                attribute_outage_observations(
                    chunk,
                    events,
                    window_hours=window_hours,
                )
            )
            if not matched.empty:
                attributed_parts[key].append(summarize_matched(matched))
            matched_event_ids[key].update(event_ids)
            matched_episode_ids[key].update(episode_ids)

    overall = combine_summaries(
        [
            part.assign(concurrent_attributed_observation_count=0)
            for part in overall_parts
        ]
    )
    coverage = load_coverage_history(coverage_path)
    dqi = load_dqi(dqi_path)
    customers = load_modeled_customers(customers_path)
    controlled_overall = attach_quality_controls(
        overall,
        coverage,
        dqi,
        customers,
        min_state_coverage=arguments.min_state_coverage,
        min_dqi=arguments.min_dqi,
    )
    support_rows = complete_support_rows(controlled_overall, years)
    if support_rows.empty:
        raise ValueError(
            "no counties meet the declared EAGLE-I support controls"
        )

    exposures = {
        hazard_name: county_exposure(
            counties,
            arguments.model_dir,
            hazard_name,
            model_hazards[hazard_name],
        )
        for hazard_name in selected_hazards
    }
    outcome_tables = []
    correlation_rows = []
    hotspot_rows = []
    attribution_rows = []
    for key, events in analysis_events.items():
        hazard_name, window_hours = key
        attributed = combine_summaries(attributed_parts[key])
        outcomes, controlled = controlled_attributed_outcomes(
            attributed,
            support_rows,
            coverage,
            dqi,
            customers,
            min_state_coverage=arguments.min_state_coverage,
            min_dqi=arguments.min_dqi,
            years=years,
        )
        outcomes.insert(0, "window_hours", window_hours)
        outcomes.insert(0, "hazard", hazard_name)
        outcome_tables.append(outcomes)
        correlations, hotspots = evaluate(
            exposures[hazard_name],
            outcomes,
            hazard_name,
            window_hours,
            permutations=arguments.permutations,
            seed=arguments.seed,
            hotspot_fraction=arguments.hotspot_fraction,
        )
        correlation_rows.extend(correlations)
        hotspot_rows.extend(hotspots)
        attribution_rows.append(
            {
                "hazard": hazard_name,
                "window_hours": window_hours,
                "is_primary_window": (
                    window_hours
                    == ATTRIBUTION[hazard_name]["primary_window"]
                ),
                "event_types": "|".join(
                    sorted(events["EVENT_TYPE"].unique())
                ),
                "reporting_scope": ATTRIBUTION[hazard_name][
                    "reporting_scope"
                ],
                "events_in_observation_interval": int(len(events)),
                "county_events_attribution_eligible": int(
                    events["attribution_eligible"].sum()
                ),
                "zone_events_requiring_crosswalk": int(
                    events["exclusion_reason"]
                    .eq("zone_requires_geographic_crosswalk")
                    .sum()
                ),
                "non_census_county_identifier_count": int(
                    events["exclusion_reason"]
                    .eq("non_census_county_identifier")
                    .sum()
                ),
                "matched_event_count": len(matched_event_ids[key]),
                "matched_episode_count": len(matched_episode_ids[key]),
                "attributed_positive_observation_count": int(
                    controlled["positive_outage_observation_count"].sum()
                ),
                "concurrent_attributed_observation_count": int(
                    controlled[
                        "concurrent_attributed_observation_count"
                    ].sum()
                ),
            }
        )

    county_outcomes = pd.concat(outcome_tables, ignore_index=True)
    county_exposures = pd.concat(exposures.values(), ignore_index=True)
    correlations = pd.DataFrame(correlation_rows)
    correlations["ordinary_p_value_bh"] = benjamini_hochberg(
        correlations["ordinary_p_value"]
    )
    correlations[
        "state_blocked_permutation_p_value_bh"
    ] = benjamini_hochberg(
        correlations["state_blocked_permutation_p_value"]
    )
    hotspots = pd.DataFrame(hotspot_rows)
    hotspots["hypergeometric_p_value_bh"] = benjamini_hochberg(
        hotspots["hypergeometric_p_value"]
    )
    attribution_summary = pd.DataFrame(attribution_rows)
    event_inventory = pd.concat(event_tables.values(), ignore_index=True)

    arguments.output_dir.mkdir(parents=True, exist_ok=True)
    outcome_path = arguments.output_dir / "county_attributed_outcomes.csv"
    exposure_path = arguments.output_dir / "county_exposure.csv"
    correlation_path = arguments.output_dir / "correlations.csv"
    hotspot_path = arguments.output_dir / "hotspots.csv"
    attribution_path = arguments.output_dir / "attribution_summary.csv"
    event_path = arguments.output_dir / "noaa_event_inventory.csv"
    manifest_path = arguments.output_dir / "run_manifest.json"
    outputs = [
        outcome_path,
        exposure_path,
        correlation_path,
        hotspot_path,
        attribution_path,
        event_path,
    ]
    atomic_write_csv(county_outcomes, outcome_path)
    atomic_write_csv(county_exposures, exposure_path)
    atomic_write_csv(correlations, correlation_path)
    atomic_write_csv(hotspots, hotspot_path)
    atomic_write_csv(attribution_summary, attribution_path)
    atomic_write_csv(event_inventory, event_path)

    artifact_paths = [
        validation_artifact_path(
            arguments.model_dir,
            model_hazards[hazard_name],
        )
        for hazard_name in selected_hazards
    ]
    configuration = {
        "start_year": arguments.start_year,
        "end_year": arguments.end_year,
        "hazards": selected_hazards,
        "attribution_windows_hours": {
            hazard: list(values)
            for hazard, values in windows.items()
        },
        "include_heavy_rain": arguments.include_heavy_rain,
        "min_state_coverage": arguments.min_state_coverage,
        "min_dqi": arguments.min_dqi,
        "eaglei_timezone": "UTC",
        "noaa_time_basis": "CZ_TIMEZONE_fixed_local_standard_to_UTC",
        "county_geography_rule": "CZ_TYPE_C_only",
        "noaa_county_identifier_rule": (
            "exact_selected_census_boundary_GEOID"
        ),
        "zone_geography_rule": "retain_for_crosswalk_review_not_attributed",
        "concurrent_event_rule": "count_snapshot_once_and_report_concurrency",
        "permutations": arguments.permutations,
        "seed": arguments.seed,
        "hotspot_fraction": arguments.hotspot_fraction,
        "numeric_tie_absolute_tolerance": NUMERIC_TIE_ATOL,
        "numeric_tie_relative_tolerance": NUMERIC_TIE_RTOL,
        "exposure_summary_roles": dict(EXPOSURE_SUMMARY_ROLES),
        "modeled_customer_denominator": "MCC_2022_static_sensitivity",
        "missing_modeled_customer_rule": (
            "retain_primary_set_normalized_sensitivities_missing"
        ),
    }
    coverage_summary = {
        "overall_positive_county_year_rows": int(len(overall)),
        "quality_eligible_overall_county_year_rows": int(
            controlled_overall["quality_eligible"].sum()
        ),
        "customer_normalization_eligible_county_year_rows": int(
            controlled_overall["customer_normalization_eligible"].sum()
        ),
        "complete_support_counties": int(
            support_rows["GEOID"].nunique()
        ),
    }
    exclusions = {
        "quality_unavailable_or_ineligible_county_year_rows": int(
            (~controlled_overall["quality_eligible"]).sum()
        ),
        "quality_eligible_rows_without_customer_denominator": int(
            (
                controlled_overall["quality_eligible"]
                & ~controlled_overall["customer_normalization_eligible"]
            ).sum()
        ),
        "noaa_zone_events_retained_for_review": int(
            event_inventory["exclusion_reason"]
            .eq("zone_requires_geographic_crosswalk")
            .sum()
        ),
        "noaa_non_census_county_identifier_rows": int(
            event_inventory["exclusion_reason"]
            .eq("non_census_county_identifier")
            .sum()
        ),
        "noaa_other_ineligible_events": int(
            (
                ~event_inventory["attribution_eligible"]
                & ~event_inventory["exclusion_reason"].eq(
                    "zone_requires_geographic_crosswalk"
                )
            ).sum()
        ),
    }
    manifest = run_manifest(
        stage="stage2_hazard_attribution",
        configuration=configuration,
        inputs=[
            arguments.model_dir / CONTRACT_FILENAME,
            arguments.county_file,
            *eagle_files,
            *noaa_files,
            *supplemental_paths,
            *artifact_paths,
        ],
        outputs=outputs,
        contract_identity=contract_identity(arguments.model_dir),
        consumer_state=repository_source_state(
            PROJECT_ROOT,
            "MHTran-validation",
        ),
        started_at=started_at,
        coverage_summary=coverage_summary,
        exclusions=exclusions,
    )
    atomic_write_json(manifest, manifest_path)
    print(f"Stage 2 results written to {arguments.output_dir}")


if __name__ == "__main__":
    main()
