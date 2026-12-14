# scripts/stage3_validation.py
# Role: run integrated multi-hazard validation
# Author: Dennies Bor
# Description: builds complete-support composites, labels lower-support
#              sensitivities, tests spatial residuals, and keeps GWR exploratory.

from __future__ import annotations

import argparse
from datetime import datetime
from datetime import timezone
from pathlib import Path

import numpy as np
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
from validation_core import build_composite_exposure
from validation_core import hotspot_comparison
from validation_core import load_coverage_history
from validation_core import load_dqi
from validation_core import load_modeled_customers
from validation_core import morans_i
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
            "Validate complete-support and sensitivity MHTran "
            "multi-hazard composites against EAGLE-I outcomes."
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
        default=Path("results/generated/stage3"),
    )
    parser.add_argument("--start-year", type=int, default=2018)
    parser.add_argument("--end-year", type=int, default=2022)
    parser.add_argument(
        "--minimum-hazard-count",
        action="append",
        type=int,
        default=[7],
        help=(
            "Add a lower-support composite sensitivity. "
            "Default is 7. The complete-hazard primary is always run."
        ),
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
    parser.add_argument("--seed", type=int, default=20240803)
    parser.add_argument("--chunk-size", type=int, default=500_000)
    parser.add_argument("--hotspot-fraction", type=float, default=0.05)
    parser.add_argument(
        "--run-gwr",
        action="store_true",
        help="Run exploratory GWR for the complete maximum composite.",
    )
    parser.add_argument(
        "--gwr-outcome",
        choices=PRIMARY_OUTCOMES,
        default="positive_observations_per_1000_covered_customer_years",
    )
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


def composite_counts(
    hazard_count: int,
    sensitivities: list[int] | None,
) -> list[int]:
    counts = {hazard_count}
    for value in sensitivities or []:
        if not 1 <= value <= hazard_count:
            raise ValueError(
                "minimum hazard count sensitivity is outside the valid range"
            )
        counts.add(value)
    return sorted(counts, reverse=True)


def queen_neighbors(spatial) -> dict[int, list[int]]:
    index = spatial.sindex
    neighbors = {}
    for position, geometry in enumerate(spatial.geometry):
        candidates = index.query(geometry, predicate="touches")
        neighbors[position] = [
            int(candidate)
            for candidate in candidates
            if int(candidate) != position
        ]
    return neighbors


def residual_spatial_statistics(
    counties,
    validation: pd.DataFrame,
    outcome_column: str,
    permutations: int,
    seed: int,
) -> dict[str, float | int | str]:
    spatial = counties.merge(
        validation[["GEOID", "multi_hazard_score", outcome_column]],
        on="GEOID",
        how="inner",
        validate="one_to_one",
    ).dropna(
        subset=["multi_hazard_score", outcome_column]
    )
    spatial = spatial.reset_index(drop=True)
    if len(spatial) < 3:
        raise ValueError("residual spatial test requires three counties")
    predictor = spatial["multi_hazard_score"].to_numpy(dtype=float)
    predictor_scale = predictor.std()
    if predictor_scale == 0:
        raise ValueError("residual spatial predictor must not be constant")
    predictor = (predictor - predictor.mean()) / predictor_scale
    response = np.log1p(
        spatial[outcome_column].to_numpy(dtype=float)
    )
    design = np.column_stack([np.ones(len(spatial)), predictor])
    coefficients = np.linalg.lstsq(
        design,
        response,
        rcond=None,
    )[0]
    residuals = response - design @ coefficients
    statistic, p_value = morans_i(
        residuals,
        queen_neighbors(spatial),
        permutations=permutations,
        seed=seed,
    )
    return {
        "complete_county_count": len(spatial),
        "response_transform": f"log1p({outcome_column})",
        "global_intercept": float(coefficients[0]),
        "global_standardized_exposure_coefficient": float(
            coefficients[1]
        ),
        "residual_morans_i": statistic,
        "residual_morans_permutation_p_value": p_value,
        "permutation_count": permutations,
        "random_seed": seed,
        "spatial_weights": "queen_contiguity_binary",
    }


def run_exploratory_gwr(
    counties,
    composite: pd.DataFrame,
    outcomes: pd.DataFrame,
    outcome_column: str,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    try:
        from joblib import parallel_config
        from mgwr.gwr import GWR
        from mgwr.sel_bw import Sel_BW
        from sklearn.preprocessing import StandardScaler
    except ModuleNotFoundError as error:
        raise ModuleNotFoundError(
            "exploratory GWR requires the optional mgwr, joblib, "
            "and scikit-learn requirements"
        ) from error
    validation = composite.merge(
        outcomes,
        on="GEOID",
        how="inner",
        validate="one_to_one",
    )
    spatial = counties.merge(
        validation,
        on="GEOID",
        how="inner",
        validate="one_to_one",
    ).dropna(
        subset=["multi_hazard_score", outcome_column]
    )
    spatial = spatial.to_crs("EPSG:5070").reset_index(drop=True)
    centroids = spatial.geometry.centroid
    coordinates = np.column_stack([centroids.x, centroids.y])
    response = np.log1p(
        spatial[[outcome_column]].to_numpy(dtype=float)
    )
    predictor = StandardScaler().fit_transform(
        spatial[["multi_hazard_score"]]
    )
    selector = Sel_BW(coordinates, response, predictor)
    with parallel_config(n_jobs=1):
        bandwidth = selector.search(criterion="AICc")
        results = GWR(
            coordinates,
            response,
            predictor,
            bandwidth,
        ).fit()
    local = pd.DataFrame(
        {
            "GEOID": spatial["GEOID"],
            "local_intercept": results.params[:, 0],
            "local_exposure_coefficient": results.params[:, 1],
            "local_exposure_coefficient_se": results.bse[:, 1],
            "local_r2": np.asarray(results.localR2).reshape(-1),
        }
    )
    summary = pd.DataFrame(
        [
            {
                "analysis_role": "exploratory_not_primary_inference",
                "outcome": outcome_column,
                "response_transform": f"log1p({outcome_column})",
                "county_count": len(spatial),
                "adaptive_bandwidth": float(bandwidth),
                "aicc": float(results.aicc),
                "global_r2": float(results.R2),
                "adjusted_r2": float(results.adj_R2),
                "local_coefficient_min": float(
                    local["local_exposure_coefficient"].min()
                ),
                "local_coefficient_max": float(
                    local["local_exposure_coefficient"].max()
                ),
            }
        ]
    )
    return local, summary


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
    hazard_names = list(hazards)
    counts = composite_counts(
        len(hazard_names),
        arguments.minimum_hazard_count,
    )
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
    exposure_tables = {
        hazard_name: county_exposure(
            counties,
            arguments.model_dir,
            hazard_name,
            hazard,
        )
        for hazard_name, hazard in hazards.items()
    }
    composites = []
    composite_lookup = {}
    for exposure_summary, exposure_role in EXPOSURE_SUMMARY_ROLES.items():
        for minimum_count in counts:
            composite = build_composite_exposure(
                exposure_tables,
                minimum_hazard_count=minimum_count,
                exposure_column=exposure_summary,
            )
            composite.insert(0, "minimum_hazard_count", minimum_count)
            composite.insert(0, "exposure_role", exposure_role)
            composite.insert(0, "exposure_summary", exposure_summary)
            composite["is_primary_composite"] = (
                exposure_summary == "max_exposure"
                and minimum_count == len(hazard_names)
            )
            composites.append(composite)
            composite_lookup[(exposure_summary, minimum_count)] = composite
    composite_output = pd.concat(composites, ignore_index=True)

    correlation_rows = []
    hotspot_rows = []
    residual_rows = []
    for key, composite in composite_lookup.items():
        exposure_summary, minimum_count = key
        validation = composite.merge(
            outcomes,
            on="GEOID",
            how="inner",
            validate="one_to_one",
        )
        validation["STATEFP"] = validation["GEOID"].str[:2]
        identity = {
            "exposure_summary": exposure_summary,
            "exposure_role": EXPOSURE_SUMMARY_ROLES[exposure_summary],
            "minimum_hazard_count": minimum_count,
            "is_primary_composite": (
                exposure_summary == "max_exposure"
                and minimum_count == len(hazard_names)
            ),
        }
        for outcome_column in PRIMARY_OUTCOMES:
            correlation_rows.append(
                {
                    **identity,
                    "outcome": outcome_column,
                    "outcome_role": OUTCOME_ROLES[outcome_column],
                    **association_statistics(
                        validation,
                        "multi_hazard_score",
                        outcome_column,
                        "STATEFP",
                        permutations=arguments.permutations,
                        seed=arguments.seed,
                    ),
                }
            )
            hotspot_rows.append(
                {
                    **identity,
                    "outcome": outcome_column,
                    "outcome_role": OUTCOME_ROLES[outcome_column],
                    "hotspot_fraction": arguments.hotspot_fraction,
                    **hotspot_comparison(
                        validation,
                        "multi_hazard_score",
                        outcome_column,
                        fraction=arguments.hotspot_fraction,
                    ),
                }
            )
            residual_rows.append(
                {
                    **identity,
                    "outcome": outcome_column,
                    "outcome_role": OUTCOME_ROLES[outcome_column],
                    **residual_spatial_statistics(
                        counties,
                        validation,
                        outcome_column,
                        permutations=arguments.permutations,
                        seed=arguments.seed,
                    ),
                }
            )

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
    residuals = pd.DataFrame(residual_rows)
    residuals[
        "residual_morans_permutation_p_value_bh"
    ] = benjamini_hochberg(
        residuals["residual_morans_permutation_p_value"]
    )

    arguments.output_dir.mkdir(parents=True, exist_ok=True)
    outcomes_path = arguments.output_dir / "county_outcomes.csv"
    support_path = arguments.output_dir / "county_exposure_support.csv"
    composite_path = arguments.output_dir / "county_composites.csv"
    correlation_path = arguments.output_dir / "correlations.csv"
    hotspot_path = arguments.output_dir / "hotspots.csv"
    residual_path = (
        arguments.output_dir / "residual_spatial_autocorrelation.csv"
    )
    manifest_path = arguments.output_dir / "run_manifest.json"
    outputs = [
        outcomes_path,
        support_path,
        composite_path,
        correlation_path,
        hotspot_path,
        residual_path,
    ]
    atomic_write_csv(outcomes, outcomes_path)
    atomic_write_csv(
        pd.concat(exposure_tables.values(), ignore_index=True),
        support_path,
    )
    atomic_write_csv(composite_output, composite_path)
    atomic_write_csv(correlations, correlation_path)
    atomic_write_csv(hotspots, hotspot_path)
    atomic_write_csv(residuals, residual_path)

    if arguments.run_gwr:
        primary = composite_lookup[
            ("max_exposure", len(hazard_names))
        ]
        local_gwr, gwr_summary = run_exploratory_gwr(
            counties,
            primary,
            outcomes,
            arguments.gwr_outcome,
        )
        local_gwr_path = arguments.output_dir / "gwr_local_results.csv"
        gwr_summary_path = arguments.output_dir / "gwr_summary.csv"
        atomic_write_csv(local_gwr, local_gwr_path)
        atomic_write_csv(gwr_summary, gwr_summary_path)
        outputs.extend([local_gwr_path, gwr_summary_path])

    artifact_paths = [
        validation_artifact_path(arguments.model_dir, hazard)
        for hazard in hazards.values()
    ]
    configuration = {
        "start_year": arguments.start_year,
        "end_year": arguments.end_year,
        "hazard_count": len(hazard_names),
        "minimum_hazard_counts": counts,
        "primary_composite": {
            "exposure_summary": "max_exposure",
            "minimum_hazard_count": len(hazard_names),
        },
        "mean_exposure_role": "declared_sensitivity",
        "lower_hazard_count_role": "declared_sensitivity",
        "min_state_coverage": arguments.min_state_coverage,
        "min_dqi": arguments.min_dqi,
        "permutations": arguments.permutations,
        "seed": arguments.seed,
        "hotspot_fraction": arguments.hotspot_fraction,
        "numeric_tie_absolute_tolerance": NUMERIC_TIE_ATOL,
        "numeric_tie_relative_tolerance": NUMERIC_TIE_RTOL,
        "residual_moran_permutation_tie_rule": (
            "absolute_statistic_inclusive_with_declared_numeric_tolerance"
        ),
        "exposure_summary_roles": dict(EXPOSURE_SUMMARY_ROLES),
        "run_gwr": arguments.run_gwr,
        "gwr_role": "exploratory_not_primary_inference",
        "gwr_outcome": arguments.gwr_outcome,
        "missing_eaglei_row_rule": "unavailable_not_zero",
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
        "complete_primary_outcome_counties": int(len(outcomes)),
        "complete_all_hazard_max_counties": int(
            composite_lookup[
                ("max_exposure", len(hazard_names))
            ]["composite_eligible"].sum()
        ),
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
        "counties_without_complete_outcome_year_support": int(
            controlled["GEOID"].nunique() - len(outcomes)
        ),
        "counties_without_all_hazard_exposure": int(
            (
                ~composite_lookup[
                    ("max_exposure", len(hazard_names))
                ]["composite_eligible"]
            ).sum()
        ),
    }
    manifest = run_manifest(
        stage="stage3_integrated_multi_hazard",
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
    print(f"Stage 3 results written to {arguments.output_dir}")


if __name__ == "__main__":
    main()
