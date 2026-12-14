# scripts/stage1_validation.py
# Role: run individual-hazard validation against quality-controlled EAGLE-I
# Author: Dennies Bor
# Description: evaluates declared MHTran exposure predictors against explicit
#              positive-snapshot outcomes with reproducible statistical output.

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
from validation_core import NUMERIC_TIE_ATOL
from validation_core import NUMERIC_TIE_RTOL
from validation_core import OFFICIAL_QUALITY_YEARS
from validation_core import aggregate_quality_controlled_outcomes
from validation_core import association_statistics
from validation_core import atomic_write_csv
from validation_core import atomic_write_json
from validation_core import attach_quality_controls
from validation_core import benjamini_hochberg
from validation_core import hotspot_comparison
from validation_core import load_coverage_history
from validation_core import load_dqi
from validation_core import load_modeled_customers
from validation_core import repository_source_state
from validation_core import run_manifest
from validation_core import select_eaglei_files
from validation_core import summarize_eaglei_files
from validation_geography import contract_identity
from validation_geography import county_exposure
from validation_geography import load_counties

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
            "Validate individual MHTran hazard exposures against "
            "quality-controlled EAGLE-I positive outage observations."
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
        default=Path("results/generated/stage1"),
    )
    parser.add_argument("--start-year", type=int, default=2018)
    parser.add_argument("--end-year", type=int, default=2022)
    parser.add_argument(
        "--hazard",
        action="append",
        help="Validation hazard ID. Repeat as needed. Default is every hazard.",
    )
    parser.add_argument(
        "--min-state-coverage",
        type=float,
        default=0.80,
        help=(
            "Minimum coverage_history min_pct_covered. "
            "Approved default is 0.80."
        ),
    )
    parser.add_argument(
        "--min-dqi",
        type=float,
        default=70.0,
        help="Minimum FEMA-region DQI. Approved default is 70.",
    )
    parser.add_argument("--permutations", type=int, default=999)
    parser.add_argument("--seed", type=int, default=20240801)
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


def evaluate(
    exposure: pd.DataFrame,
    outcomes: pd.DataFrame,
    permutations: int,
    seed: int,
    hotspot_fraction: float,
) -> tuple[list[dict[str, object]], list[dict[str, object]]]:
    hazard_name = str(exposure["hazard"].iloc[0])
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
            correlations.append(
                {
                    "hazard": hazard_name,
                    "exposure_summary": exposure_column,
                    "exposure_role": exposure_role,
                    "outcome": outcome_column,
                    "outcome_role": OUTCOME_ROLES[outcome_column],
                    **statistics,
                }
            )
            hotspots.append(
                {
                    "hazard": hazard_name,
                    "exposure_summary": exposure_column,
                    "exposure_role": exposure_role,
                    "outcome": outcome_column,
                    "outcome_role": OUTCOME_ROLES[outcome_column],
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

    hazards = load_validation_hazards(arguments.model_dir)
    selected_hazards = arguments.hazard or list(hazards)
    unknown = sorted(set(selected_hazards) - set(hazards))
    if unknown:
        raise ValueError(f"unknown validation hazards: {unknown}")

    eagle_files = select_eaglei_files(
        eagle_dir,
        arguments.start_year,
        arguments.end_year,
    )
    raw_outcomes = summarize_eaglei_files(
        eagle_files,
        chunksize=arguments.chunk_size,
    )
    controlled = attach_quality_controls(
        raw_outcomes,
        load_coverage_history(coverage_path),
        load_dqi(dqi_path),
        load_modeled_customers(customers_path),
        min_state_coverage=arguments.min_state_coverage,
        min_dqi=arguments.min_dqi,
    )
    outcomes = aggregate_quality_controlled_outcomes(
        controlled,
        required_years=years,
    )
    if outcomes.empty:
        raise ValueError(
            "no counties meet the declared coverage, DQI, and year support"
        )

    counties = load_counties(arguments.county_file)
    exposure_tables = [
        county_exposure(
            counties,
            arguments.model_dir,
            hazard_name,
            hazards[hazard_name],
        )
        for hazard_name in selected_hazards
    ]
    exposure_output = pd.concat(exposure_tables, ignore_index=True)

    correlation_rows = []
    hotspot_rows = []
    for exposure in exposure_tables:
        correlations, hotspots = evaluate(
            exposure,
            outcomes,
            permutations=arguments.permutations,
            seed=arguments.seed,
            hotspot_fraction=arguments.hotspot_fraction,
        )
        correlation_rows.extend(correlations)
        hotspot_rows.extend(hotspots)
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

    arguments.output_dir.mkdir(parents=True, exist_ok=True)
    outcomes_path = arguments.output_dir / "county_outcomes.csv"
    exposure_path = arguments.output_dir / "county_exposure.csv"
    correlations_path = arguments.output_dir / "correlations.csv"
    hotspots_path = arguments.output_dir / "hotspots.csv"
    manifest_path = arguments.output_dir / "run_manifest.json"
    outputs = [
        outcomes_path,
        exposure_path,
        correlations_path,
        hotspots_path,
    ]
    atomic_write_csv(outcomes, outcomes_path)
    atomic_write_csv(exposure_output, exposure_path)
    atomic_write_csv(correlations, correlations_path)
    atomic_write_csv(hotspots, hotspots_path)

    artifact_paths = [
        validation_artifact_path(arguments.model_dir, hazards[name])
        for name in selected_hazards
    ]
    configuration = {
        "start_year": arguments.start_year,
        "end_year": arguments.end_year,
        "hazards": selected_hazards,
        "min_state_coverage": arguments.min_state_coverage,
        "min_dqi": arguments.min_dqi,
        "interval_minutes": 15,
        "permutations": arguments.permutations,
        "seed": arguments.seed,
        "hotspot_fraction": arguments.hotspot_fraction,
        "numeric_tie_absolute_tolerance": NUMERIC_TIE_ATOL,
        "numeric_tie_relative_tolerance": NUMERIC_TIE_RTOL,
        "exposure_summary_roles": dict(EXPOSURE_SUMMARY_ROLES),
        "missing_eaglei_row_rule": "unavailable_not_zero",
        "primary_county_year_rule": "all_declared_years_quality_eligible",
        "modeled_customer_denominator": "MCC_2022_static_sensitivity",
        "missing_modeled_customer_rule": (
            "retain_primary_set_normalized_sensitivities_missing"
        ),
    }
    coverage_summary = {
        "positive_county_year_rows": int(len(raw_outcomes)),
        "quality_eligible_county_year_rows": int(
            controlled["quality_eligible"].sum()
        ),
        "customer_normalization_eligible_county_year_rows": int(
            controlled["customer_normalization_eligible"].sum()
        ),
        "complete_primary_counties": int(len(outcomes)),
    }
    exclusions = {
        "quality_unavailable_or_ineligible_county_year_rows": int(
            (~controlled["quality_eligible"]).sum()
        ),
        "quality_eligible_rows_without_customer_denominator": int(
            (
                controlled["quality_eligible"]
                & ~controlled["customer_normalization_eligible"]
            ).sum()
        ),
        "counties_without_complete_primary_year_support": int(
            controlled["GEOID"].nunique() - len(outcomes)
        ),
    }
    manifest = run_manifest(
        stage="stage1_individual_hazard",
        configuration=configuration,
        inputs=[
            arguments.model_dir / CONTRACT_FILENAME,
            arguments.county_file,
            *eagle_files,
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
    print(f"Stage 1 results written to {arguments.output_dir}")


if __name__ == "__main__":
    main()
