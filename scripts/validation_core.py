# scripts/validation_core.py
# Role: provide shared, testable preparation and inference for validation
# Author: Dennies Bor
# Description: enforces explicit EAGLE-I support, NOAA time conversion,
#              county exposure support, outcome names, and reproducible output.

from __future__ import annotations

import json
import math
import os
import platform
import re
import subprocess
import tempfile
from collections.abc import Collection
from collections.abc import Mapping
from collections.abc import Sequence
from datetime import datetime
from datetime import timedelta
from datetime import timezone
from hashlib import sha256
from importlib.metadata import PackageNotFoundError
from importlib.metadata import version
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import hypergeom
from scipy.stats import spearmanr

EAGLE_FILE_PATTERN = re.compile(r"^eaglei_outages_(\d{4})\.csv$")
NOAA_FILE_PATTERN = re.compile(
    r"^StormEvents_details.*_d(\d{4})_.*\.csv(?:\.gz)?$"
)
NOAA_OFFSET_PATTERN = re.compile(r"([+-])(\d{1,2})(?::?(\d{2}))?$")
COUNTY_GEOID_PATTERN = re.compile(r"^\d{1,5}$")
OFFICIAL_QUALITY_YEARS = frozenset(range(2018, 2023))
NUMERIC_TIE_RTOL = 1e-12
NUMERIC_TIE_ATOL = 1e-12
EXPOSURE_SUMMARY_ROLES = {
    "max_exposure": "primary_exposure_metric",
    "mean_exposure": "declared_exposure_sensitivity",
}
SOURCE_SUFFIXES = frozenset({".json", ".py", ".toml", ".yaml", ".yml"})
EAGLE_REQUIRED_FIELDS = frozenset({"fips_code", "run_start_time"})
EAGLE_OUTAGE_FIELDS = frozenset({"sum", "customers_out"})
NOAA_REQUIRED_FIELDS = frozenset(
    {
        "BEGIN_DATE_TIME",
        "END_DATE_TIME",
        "STATE",
        "CZ_TYPE",
        "CZ_FIPS",
        "CZ_TIMEZONE",
        "EVENT_TYPE",
        "EVENT_ID",
        "EPISODE_ID",
    }
)
NOAA_OPTIONAL_FIELDS = frozenset(
    {
        "CZ_NAME",
        "BEGIN_LAT",
        "BEGIN_LON",
        "END_LAT",
        "END_LON",
    }
)

STATE_METADATA = {
    "ALABAMA": ("AL", "01", 4),
    "ALASKA": ("AK", "02", 10),
    "ARIZONA": ("AZ", "04", 9),
    "ARKANSAS": ("AR", "05", 6),
    "CALIFORNIA": ("CA", "06", 9),
    "COLORADO": ("CO", "08", 8),
    "CONNECTICUT": ("CT", "09", 1),
    "DELAWARE": ("DE", "10", 3),
    "DISTRICT OF COLUMBIA": ("DC", "11", 3),
    "FLORIDA": ("FL", "12", 4),
    "GEORGIA": ("GA", "13", 4),
    "HAWAII": ("HI", "15", 9),
    "IDAHO": ("ID", "16", 10),
    "ILLINOIS": ("IL", "17", 5),
    "INDIANA": ("IN", "18", 5),
    "IOWA": ("IA", "19", 7),
    "KANSAS": ("KS", "20", 7),
    "KENTUCKY": ("KY", "21", 4),
    "LOUISIANA": ("LA", "22", 6),
    "MAINE": ("ME", "23", 1),
    "MARYLAND": ("MD", "24", 3),
    "MASSACHUSETTS": ("MA", "25", 1),
    "MICHIGAN": ("MI", "26", 5),
    "MINNESOTA": ("MN", "27", 5),
    "MISSISSIPPI": ("MS", "28", 4),
    "MISSOURI": ("MO", "29", 7),
    "MONTANA": ("MT", "30", 8),
    "NEBRASKA": ("NE", "31", 7),
    "NEVADA": ("NV", "32", 9),
    "NEW HAMPSHIRE": ("NH", "33", 1),
    "NEW JERSEY": ("NJ", "34", 2),
    "NEW MEXICO": ("NM", "35", 6),
    "NEW YORK": ("NY", "36", 2),
    "NORTH CAROLINA": ("NC", "37", 4),
    "NORTH DAKOTA": ("ND", "38", 8),
    "OHIO": ("OH", "39", 5),
    "OKLAHOMA": ("OK", "40", 6),
    "OREGON": ("OR", "41", 10),
    "PENNSYLVANIA": ("PA", "42", 3),
    "PUERTO RICO": ("PR", "72", 2),
    "RHODE ISLAND": ("RI", "44", 1),
    "SOUTH CAROLINA": ("SC", "45", 4),
    "SOUTH DAKOTA": ("SD", "46", 8),
    "TENNESSEE": ("TN", "47", 4),
    "TEXAS": ("TX", "48", 6),
    "UTAH": ("UT", "49", 8),
    "VERMONT": ("VT", "50", 1),
    "VIRGIN ISLANDS": ("VI", "78", 2),
    "VIRGINIA": ("VA", "51", 3),
    "WASHINGTON": ("WA", "53", 10),
    "WEST VIRGINIA": ("WV", "54", 3),
    "WISCONSIN": ("WI", "55", 5),
    "WYOMING": ("WY", "56", 8),
}
STATE_BY_FIPS = {
    item[1]: (item[0], item[2])
    for item in STATE_METADATA.values()
}
STATE_FIPS_BY_NAME = {
    name: item[1]
    for name, item in STATE_METADATA.items()
}


def sha256_file(path: Path) -> str:
    digest = sha256()
    with path.open("rb") as source:
        for block in iter(lambda: source.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def select_eaglei_files(
    directory: Path,
    start_year: int,
    end_year: int,
) -> list[Path]:
    if start_year > end_year:
        raise ValueError("EAGLE-I start year must not exceed end year")
    by_year: dict[int, Path] = {}
    for path in directory.glob("eaglei_outages_*.csv"):
        match = EAGLE_FILE_PATTERN.fullmatch(path.name)
        if match is None:
            continue
        year = int(match.group(1))
        if year in by_year:
            raise ValueError(f"duplicate EAGLE-I file for {year}")
        by_year[year] = path

    expected = list(range(start_year, end_year + 1))
    missing = [year for year in expected if year not in by_year]
    if missing:
        raise FileNotFoundError(
            f"EAGLE-I year sequence is incomplete, missing {missing}"
        )
    return [by_year[year] for year in expected]


def eaglei_year(path: Path) -> int:
    match = EAGLE_FILE_PATTERN.fullmatch(path.name)
    if match is None:
        raise ValueError(f"invalid EAGLE-I filename: {path.name}")
    return int(match.group(1))


def select_noaa_files(
    directory: Path,
    start_year: int,
    end_year: int,
) -> list[Path]:
    if start_year > end_year:
        raise ValueError("NOAA start year must not exceed end year")
    by_year: dict[int, Path] = {}
    for path in directory.glob("StormEvents_details*.csv*"):
        match = NOAA_FILE_PATTERN.fullmatch(path.name)
        if match is None:
            continue
        year = int(match.group(1))
        if year in by_year:
            raise ValueError(f"duplicate NOAA details file for {year}")
        by_year[year] = path
    expected = list(range(start_year, end_year + 1))
    missing = [year for year in expected if year not in by_year]
    if missing:
        raise FileNotFoundError(
            f"NOAA Storm Events year sequence is incomplete, missing {missing}"
        )
    return [by_year[year] for year in expected]


def normalize_county_geoids(
    values: pd.Series,
    source: str,
) -> pd.Series:
    normalized = values.astype("string").str.strip()
    invalid = normalized.isna() | ~normalized.str.fullmatch(
        COUNTY_GEOID_PATTERN,
        na=False,
    )
    if invalid.any():
        examples = sorted(normalized.loc[invalid].dropna().unique())[:5]
        raise ValueError(
            f"{source} has invalid county identifiers: {examples}"
        )
    return normalized.str.zfill(5)


def validate_eaglei_file_schema(path: Path) -> str:
    header = set(pd.read_csv(path, nrows=0).columns)
    missing = sorted(EAGLE_REQUIRED_FIELDS - header)
    if missing:
        raise ValueError(f"{path} EAGLE-I fields missing: {missing}")
    outage_columns = sorted(EAGLE_OUTAGE_FIELDS & header)
    if len(outage_columns) != 1:
        raise ValueError(
            f"{path} must contain exactly one outage-value field"
        )
    return outage_columns[0]


def inspect_eaglei_geoids(
    paths: Sequence[Path],
    chunksize: int = 500_000,
) -> dict[str, object]:
    if chunksize < 1:
        raise ValueError("EAGLE-I inspection chunk size must be positive")
    geoids: set[str] = set()
    row_count = 0
    for path in paths:
        validate_eaglei_file_schema(path)
        for frame in pd.read_csv(
            path,
            usecols=["fips_code"],
            dtype={"fips_code": "string"},
            chunksize=chunksize,
        ):
            normalized = normalize_county_geoids(
                frame["fips_code"],
                str(path),
            )
            geoids.update(normalized.unique())
            row_count += len(frame)
    return {
        "row_count": row_count,
        "county_count": len(geoids),
        "geoids": sorted(geoids),
    }


def validate_noaa_file_schema(path: Path) -> set[str]:
    header = set(pd.read_csv(path, nrows=0, encoding="latin-1").columns)
    missing = sorted(NOAA_REQUIRED_FIELDS - header)
    if missing:
        raise ValueError(f"{path} NOAA fields missing: {missing}")
    return header


def inspect_noaa_county_geoids(
    paths: Sequence[Path],
) -> dict[str, object]:
    geoids: set[str] = set()
    county_row_count = 0
    unattributable_county_row_count = 0
    for path in paths:
        validate_noaa_file_schema(path)
        frame = pd.read_csv(
            path,
            usecols=["STATE", "CZ_TYPE", "CZ_FIPS"],
            encoding="latin-1",
            low_memory=False,
        )
        county_rows = frame[
            frame["CZ_TYPE"].astype("string").str.strip().str.upper().eq("C")
        ].copy()
        county_row_count += len(county_rows)
        state_fips = (
            county_rows["STATE"]
            .astype("string")
            .str.strip()
            .str.upper()
            .map(STATE_FIPS_BY_NAME)
        )
        county_fips = pd.to_numeric(
            county_rows["CZ_FIPS"],
            errors="coerce",
        ).astype("Int64")
        valid = state_fips.notna() & county_fips.between(0, 999)
        unattributable_county_row_count += int((~valid).sum())
        normalized = (
            state_fips.loc[valid]
            + county_fips.loc[valid].astype("string").str.zfill(3)
        )
        geoids.update(normalized.unique())
    return {
        "county_row_count": county_row_count,
        "unattributable_county_row_count": (
            unattributable_county_row_count
        ),
        "county_count": len(geoids),
        "geoids": sorted(geoids),
    }


def iter_eaglei_chunks(
    paths: Sequence[Path],
    chunksize: int = 500_000,
):
    if chunksize < 1:
        raise ValueError("EAGLE-I chunk size must be positive")
    for path in paths:
        year = eaglei_year(path)
        outage_column = validate_eaglei_file_schema(path)
        header = pd.read_csv(path, nrows=0).columns
        usecols = [
            "fips_code",
            "run_start_time",
            outage_column,
        ]
        if "state" in header:
            usecols.append("state")
        for frame in pd.read_csv(
            path,
            usecols=usecols,
            dtype={"fips_code": "string"},
            chunksize=chunksize,
        ):
            yield normalize_eaglei_frame(frame, year)


def summarize_eaglei_files(
    paths: Sequence[Path],
    chunksize: int = 500_000,
) -> pd.DataFrame:
    partial = [
        summarize_eaglei_observations(chunk)
        for chunk in iter_eaglei_chunks(paths, chunksize=chunksize)
        if not chunk.empty
    ]
    if not partial:
        return pd.DataFrame(
            columns=[
                "GEOID",
                "year",
                "positive_outage_observation_count",
                "customer_outage_sample_sum",
                "first_positive_observation_utc",
                "last_positive_observation_utc",
            ]
        )
    combined = pd.concat(partial, ignore_index=True)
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
        )
    )


def declared_observation_interval(
    start_year: int,
    end_year: int,
) -> tuple[pd.Timestamp, pd.Timestamp]:
    if start_year > end_year:
        raise ValueError("observation start year must not exceed end year")
    start = pd.Timestamp(
        year=start_year,
        month=1,
        day=1,
        tz="UTC",
    )
    end = (
        pd.Timestamp(
            year=end_year + 1,
            month=1,
            day=1,
            tz="UTC",
        )
        - pd.Timedelta(nanoseconds=1)
    )
    return start, end


def normalize_eaglei_frame(
    frame: pd.DataFrame,
    year: int,
) -> pd.DataFrame:
    outage_columns = [
        column
        for column in ("sum", "customers_out")
        if column in frame.columns
    ]
    if len(outage_columns) != 1:
        raise ValueError(
            "EAGLE-I data must contain exactly one of sum or customers_out"
        )
    required = {"fips_code", "run_start_time", outage_columns[0]}
    missing = sorted(required - set(frame.columns))
    if missing:
        raise ValueError(f"EAGLE-I fields missing: {missing}")

    normalized = frame.rename(
        columns={outage_columns[0]: "customers_out"}
    ).copy()
    normalized["GEOID"] = normalize_county_geoids(
        normalized["fips_code"],
        "EAGLE-I data",
    )
    normalized["run_start_time_utc"] = pd.to_datetime(
        normalized["run_start_time"],
        errors="coerce",
        utc=True,
    ).astype("datetime64[ns, UTC]")
    normalized["customers_out"] = pd.to_numeric(
        normalized["customers_out"],
        errors="coerce",
    )
    normalized["year"] = year
    normalized = normalized.dropna(
        subset=["GEOID", "run_start_time_utc", "customers_out"]
    )
    normalized = normalized[normalized["customers_out"] > 0].copy()

    duplicate = normalized.duplicated(
        ["GEOID", "run_start_time_utc"],
        keep=False,
    )
    if duplicate.any():
        values_per_observation = (
            normalized.loc[duplicate]
            .groupby(["GEOID", "run_start_time_utc"])["customers_out"]
            .nunique()
        )
        if (values_per_observation > 1).any():
            raise ValueError(
                "conflicting EAGLE-I values share a county and timestamp"
            )
        normalized = normalized.drop_duplicates(
            ["GEOID", "run_start_time_utc"]
        )

    columns = [
        "GEOID",
        "run_start_time_utc",
        "customers_out",
        "year",
    ]
    if "state" in normalized:
        columns.append("state")
    return normalized[columns].reset_index(drop=True)


def summarize_eaglei_observations(
    observations: pd.DataFrame,
) -> pd.DataFrame:
    required = {
        "GEOID",
        "year",
        "run_start_time_utc",
        "customers_out",
    }
    missing = sorted(required - set(observations))
    if missing:
        raise ValueError(f"normalized EAGLE-I fields missing: {missing}")
    return (
        observations.groupby(["GEOID", "year"], as_index=False)
        .agg(
            positive_outage_observation_count=(
                "run_start_time_utc",
                "size",
            ),
            customer_outage_sample_sum=("customers_out", "sum"),
            first_positive_observation_utc=(
                "run_start_time_utc",
                "min",
            ),
            last_positive_observation_utc=(
                "run_start_time_utc",
                "max",
            ),
        )
    )


def load_coverage_history(path: Path) -> pd.DataFrame:
    frame = pd.read_csv(path)
    required = {
        "year",
        "state",
        "total_customers",
        "min_covered",
        "max_covered",
        "min_pct_covered",
        "max_pct_covered",
    }
    missing = sorted(required - set(frame))
    if missing:
        raise ValueError(f"coverage history fields missing: {missing}")
    frame = frame.copy()
    frame["year"] = pd.to_datetime(
        frame["year"],
        format="%m/%d/%y",
        errors="raise",
    ).dt.year
    frame["state"] = frame["state"].astype("string").str.upper()
    for column in ("min_pct_covered", "max_pct_covered"):
        frame[column] = pd.to_numeric(frame[column], errors="raise")
        if not frame[column].between(0, 1).all():
            raise ValueError(f"{column} must be a fraction from zero to one")
    if (frame["min_pct_covered"] > frame["max_pct_covered"]).any():
        raise ValueError("minimum coverage exceeds maximum coverage")
    if frame.duplicated(["state", "year"]).any():
        raise ValueError("coverage history has duplicate state-year rows")
    return frame


def load_dqi(path: Path) -> pd.DataFrame:
    frame = pd.read_csv(path)
    required = {
        "fema",
        "year",
        "success_rate",
        "percent_enabled",
        "spatial_precision",
        "cust_coverage",
        "DQI",
    }
    missing = sorted(required - set(frame))
    if missing:
        raise ValueError(f"DQI fields missing: {missing}")
    frame = frame.rename(columns={"DQI": "dqi"}).copy()
    numeric = [
        "fema",
        "year",
        "success_rate",
        "percent_enabled",
        "spatial_precision",
        "cust_coverage",
        "dqi",
    ]
    frame[numeric] = frame[numeric].apply(
        pd.to_numeric,
        errors="raise",
    )
    quality_columns = [
        "success_rate",
        "percent_enabled",
        "spatial_precision",
        "cust_coverage",
        "dqi",
    ]
    if not frame[quality_columns].apply(
        lambda column: column.between(0, 100).all()
    ).all():
        raise ValueError("DQI percentages must be from zero to 100")
    if frame.duplicated(["fema", "year"]).any():
        raise ValueError("DQI has duplicate FEMA-region-year rows")
    return frame


def load_modeled_customers(path: Path) -> pd.DataFrame:
    frame = pd.read_csv(
        path,
        encoding="utf-8-sig",
        dtype={"County_FIPS": "string"},
    )
    required = {"County_FIPS", "Customers"}
    missing = sorted(required - set(frame))
    if missing:
        raise ValueError(f"MCC fields missing: {missing}")
    county_fips = frame["County_FIPS"].str.strip()
    total_rows = county_fips.eq("Grand Total").fillna(False)
    if total_rows.sum() > 1:
        raise ValueError("MCC has more than one Grand Total row")
    frame = frame.loc[~total_rows].copy()
    normalized = pd.DataFrame(
        {
            "GEOID": normalize_county_geoids(
                frame["County_FIPS"],
                "MCC",
            ),
            "modeled_customers_2022": pd.to_numeric(
                frame["Customers"],
                errors="raise",
            ),
        }
    )
    if normalized.duplicated("GEOID").any():
        raise ValueError("MCC has duplicate county rows")
    if (normalized["modeled_customers_2022"] <= 0).any():
        raise ValueError("MCC modeled customers must be positive")
    return normalized


def attach_quality_controls(
    outcomes: pd.DataFrame,
    coverage: pd.DataFrame,
    dqi: pd.DataFrame,
    modeled_customers: pd.DataFrame,
    min_state_coverage: float,
    min_dqi: float,
    interval_minutes: int = 15,
) -> pd.DataFrame:
    if not 0 <= min_state_coverage <= 1:
        raise ValueError("minimum state coverage must be from zero to one")
    if not 0 <= min_dqi <= 100:
        raise ValueError("minimum DQI must be from zero to 100")
    if interval_minutes <= 0:
        raise ValueError("observation interval must be positive")

    controlled = outcomes.copy()
    controlled["STATEFP"] = controlled["GEOID"].str[:2]
    controlled["state"] = controlled["STATEFP"].map(
        lambda value: STATE_BY_FIPS.get(value, (None, None))[0]
    )
    controlled["fema"] = controlled["STATEFP"].map(
        lambda value: STATE_BY_FIPS.get(value, (None, None))[1]
    )
    controlled = controlled.merge(
        coverage,
        on=["state", "year"],
        how="left",
        validate="many_to_one",
    )
    controlled = controlled.merge(
        dqi,
        on=["fema", "year"],
        how="left",
        validate="many_to_one",
    )
    controlled = controlled.merge(
        modeled_customers,
        on="GEOID",
        how="left",
        validate="many_to_one",
    )
    controlled["quality_data_available"] = controlled[
        ["min_pct_covered", "dqi"]
    ].notna().all(axis=1)
    controlled["customer_denominator_available"] = controlled[
        "modeled_customers_2022"
    ].notna()
    controlled["quality_eligible"] = (
        controlled["quality_data_available"]
        & controlled["min_pct_covered"].ge(min_state_coverage)
        & controlled["dqi"].ge(min_dqi)
    )
    controlled["customer_normalization_eligible"] = (
        controlled["quality_eligible"]
        & controlled["customer_denominator_available"]
    )
    controlled["covered_modeled_customers_lower"] = (
        controlled["modeled_customers_2022"]
        * controlled["min_pct_covered"]
    ).where(controlled["customer_normalization_eligible"])
    controlled["recorded_customer_outage_hours"] = (
        controlled["customer_outage_sample_sum"]
        * interval_minutes
        / 60
    ).where(controlled["quality_eligible"])
    return controlled


def aggregate_quality_controlled_outcomes(
    controlled: pd.DataFrame,
    required_years: Sequence[int],
) -> pd.DataFrame:
    expected = set(required_years)
    eligible = controlled[controlled["quality_eligible"]].copy()
    if eligible.empty:
        return pd.DataFrame(
            columns=[
                "GEOID",
                "positive_outage_observation_count",
                "customer_outage_sample_sum",
                "recorded_customer_outage_hours",
                "eligible_year_count",
                "customer_normalization_eligible_year_count",
                "covered_customer_years_lower",
                "positive_observations_per_1000_covered_customer_years",
                "sample_sum_per_covered_customer_year",
                "recorded_customer_outage_hours_per_covered_customer_year",
            ]
        )
    year_sets = eligible.groupby("GEOID")["year"].agg(
        lambda values: set(values)
    )
    complete_geoids = year_sets[
        year_sets.map(lambda values: values == expected)
    ].index
    eligible = eligible[eligible["GEOID"].isin(complete_geoids)]
    aggregated = (
        eligible.groupby("GEOID", as_index=False)
        .agg(
            positive_outage_observation_count=(
                "positive_outage_observation_count",
                "sum",
            ),
            customer_outage_sample_sum=(
                "customer_outage_sample_sum",
                "sum",
            ),
            recorded_customer_outage_hours=(
                "recorded_customer_outage_hours",
                "sum",
            ),
            eligible_year_count=("year", "nunique"),
            mean_min_state_coverage=("min_pct_covered", "mean"),
            mean_dqi=("dqi", "mean"),
        )
    )
    normalization = eligible[
        eligible["customer_normalization_eligible"]
    ].copy()
    normalization_year_sets = normalization.groupby("GEOID")["year"].agg(
        lambda values: set(values)
    )
    complete_normalization_geoids = normalization_year_sets[
        normalization_year_sets.map(lambda values: values == expected)
    ].index
    normalization = normalization[
        normalization["GEOID"].isin(complete_normalization_geoids)
    ]
    denominators = (
        normalization.groupby("GEOID", as_index=False)
        .agg(
            customer_normalization_eligible_year_count=(
                "year",
                "nunique",
            ),
            covered_customer_years_lower=(
                "covered_modeled_customers_lower",
                "sum",
            ),
        )
    )
    aggregated = aggregated.merge(
        denominators,
        on="GEOID",
        how="left",
        validate="one_to_one",
    )
    denominator = aggregated["covered_customer_years_lower"]
    aggregated[
        "positive_observations_per_1000_covered_customer_years"
    ] = (
        1000
        * aggregated["positive_outage_observation_count"]
        / denominator
    )
    aggregated["sample_sum_per_covered_customer_year"] = (
        aggregated["customer_outage_sample_sum"] / denominator
    )
    aggregated[
        "recorded_customer_outage_hours_per_covered_customer_year"
    ] = aggregated["recorded_customer_outage_hours"] / denominator
    return aggregated


def noaa_timezone_offset(value: object) -> timezone:
    if not isinstance(value, str):
        raise ValueError("NOAA CZ_TIMEZONE must be a string")
    match = NOAA_OFFSET_PATTERN.search(value.strip().upper())
    if match is None:
        raise ValueError(f"unsupported NOAA CZ_TIMEZONE: {value}")
    sign = 1 if match.group(1) == "+" else -1
    hours = int(match.group(2))
    minutes = int(match.group(3) or 0)
    if hours > 14 or minutes >= 60:
        raise ValueError(f"invalid NOAA CZ_TIMEZONE offset: {value}")
    return timezone(sign * timedelta(hours=hours, minutes=minutes))


def noaa_local_standard_to_utc(
    values: pd.Series,
    timezones: pd.Series,
) -> pd.Series:
    if len(values) != len(timezones):
        raise ValueError("NOAA timestamps and timezones must have equal length")
    converted: list[pd.Timestamp | pd.NaT] = []
    for value, zone in zip(values, timezones, strict=True):
        timestamp = pd.to_datetime(
            value,
            format="%d-%b-%y %H:%M:%S",
            errors="coerce",
        )
        if pd.isna(timestamp) or pd.isna(zone):
            converted.append(pd.NaT)
            continue
        try:
            offset = noaa_timezone_offset(zone)
        except ValueError:
            converted.append(pd.NaT)
            continue
        converted.append(
            timestamp.tz_localize(offset).tz_convert("UTC")
        )
    return pd.Series(
        converted,
        index=values.index,
        dtype="datetime64[ns, UTC]",
    )


def prepare_noaa_events(
    frame: pd.DataFrame,
    event_types: Sequence[str],
    valid_county_geoids: Collection[str],
) -> pd.DataFrame:
    valid_geoids = set(valid_county_geoids)
    if not valid_geoids:
        raise ValueError("valid Census county GEOIDs must not be empty")
    required = {
        "BEGIN_DATE_TIME",
        "END_DATE_TIME",
        "STATE",
        "CZ_TYPE",
        "CZ_FIPS",
        "CZ_TIMEZONE",
        "EVENT_TYPE",
        "EVENT_ID",
        "EPISODE_ID",
    }
    missing = sorted(required - set(frame))
    if missing:
        raise ValueError(f"NOAA fields missing: {missing}")
    events = frame.copy()
    events["EVENT_TYPE"] = (
        events["EVENT_TYPE"].astype("string").str.strip()
    )
    events["CZ_TYPE"] = (
        events["CZ_TYPE"].astype("string").str.strip().str.upper()
    )
    events = events[events["EVENT_TYPE"].isin(event_types)].copy()
    events["event_start_utc"] = noaa_local_standard_to_utc(
        events["BEGIN_DATE_TIME"],
        events["CZ_TIMEZONE"],
    )
    events["event_end_utc"] = noaa_local_standard_to_utc(
        events["END_DATE_TIME"],
        events["CZ_TIMEZONE"],
    )
    events["STATEFP"] = (
        events["STATE"]
        .astype("string")
        .str.strip()
        .str.upper()
        .map(STATE_FIPS_BY_NAME)
    )
    numeric_county_fips = pd.to_numeric(
        events["CZ_FIPS"],
        errors="coerce",
    )
    valid_county_fips = (
        numeric_county_fips.notna()
        & numeric_county_fips.mod(1).eq(0)
        & numeric_county_fips.between(0, 999)
    )
    county_fips = (
        numeric_county_fips.where(valid_county_fips)
        .astype("Int64")
        .astype("string")
        .str.zfill(3)
    )
    events["GEOID"] = (
        events["STATEFP"] + county_fips
    ).where(events["CZ_TYPE"].eq("C"))
    events["census_county_identifier"] = events["GEOID"].isin(
        valid_geoids
    )
    events["attribution_eligible"] = (
        events["CZ_TYPE"].eq("C")
        & events["GEOID"].notna()
        & events["census_county_identifier"]
        & events["event_start_utc"].notna()
        & events["event_end_utc"].notna()
        & events["event_end_utc"].ge(events["event_start_utc"])
    )
    events["exclusion_reason"] = pd.NA
    events.loc[
        events["CZ_TYPE"].eq("Z"),
        "exclusion_reason",
    ] = "zone_requires_geographic_crosswalk"
    events.loc[
        ~events["CZ_TYPE"].isin(["C", "Z"]),
        "exclusion_reason",
    ] = "marine_or_unknown_geography"
    events.loc[
        events["CZ_TYPE"].eq("C") & events["STATEFP"].isna(),
        "exclusion_reason",
    ] = "unmapped_state"
    events.loc[
        events["CZ_TYPE"].eq("C") & county_fips.isna(),
        "exclusion_reason",
    ] = "invalid_county_fips"
    events.loc[
        events["CZ_TYPE"].eq("C")
        & events["GEOID"].notna()
        & ~events["census_county_identifier"],
        "exclusion_reason",
    ] = "non_census_county_identifier"
    events.loc[
        events["event_start_utc"].isna() | events["event_end_utc"].isna(),
        "exclusion_reason",
    ] = "invalid_time_or_timezone"
    events.loc[
        events["event_end_utc"].lt(events["event_start_utc"]),
        "exclusion_reason",
    ] = "event_end_before_start"
    return events


def restrict_events_to_observation_interval(
    events: pd.DataFrame,
    observation_start_utc: pd.Timestamp,
    observation_end_utc: pd.Timestamp,
    window_hours: int,
) -> pd.DataFrame:
    if observation_start_utc.tzinfo is None or observation_end_utc.tzinfo is None:
        raise ValueError("observation interval must be timezone-aware")
    window = pd.Timedelta(hours=window_hours)
    overlaps = (
        events["event_start_utc"].le(observation_end_utc)
        & (events["event_end_utc"] + window).ge(observation_start_utc)
    )
    return events[overlaps].copy()


def attribute_outage_observations(
    observations: pd.DataFrame,
    events: pd.DataFrame,
    window_hours: int,
) -> tuple[pd.DataFrame, set[object], set[object]]:
    eligible = events[events["attribution_eligible"]].copy()
    eligible["attribution_end_utc"] = (
        eligible["event_end_utc"] + pd.Timedelta(hours=window_hours)
    )
    matched_parts = []
    matched_event_ids: set[object] = set()
    matched_episode_ids: set[object] = set()
    for geoid, county_observations in observations.groupby("GEOID"):
        county_events = eligible[eligible["GEOID"].eq(geoid)]
        if county_events.empty:
            continue
        times = county_observations["run_start_time_utc"].sort_values()
        time_values = (
            times.astype("datetime64[ns, UTC]")
            .astype("int64")
            .to_numpy()
        )
        starts = np.sort(
            county_events["event_start_utc"]
            .astype("datetime64[ns, UTC]")
            .astype("int64")
            .to_numpy()
        )
        ends = np.sort(
            county_events["attribution_end_utc"]
            .astype("datetime64[ns, UTC]")
            .astype("int64")
            .to_numpy()
        )
        concurrent = (
            np.searchsorted(starts, time_values, side="right")
            - np.searchsorted(ends, time_values, side="left")
        )
        selected = county_observations.loc[times.index].copy()
        selected["concurrent_event_count"] = concurrent
        selected = selected[selected["concurrent_event_count"] > 0]
        if selected.empty:
            continue
        matched_parts.append(selected)
        selected_times = np.sort(
            selected["run_start_time_utc"]
            .astype("datetime64[ns, UTC]")
            .astype("int64")
            .to_numpy()
        )
        for event in county_events.itertuples(index=False):
            start = event.event_start_utc.value
            end = event.attribution_end_utc.value
            position = np.searchsorted(selected_times, start, side="left")
            if position < len(selected_times) and selected_times[position] <= end:
                matched_event_ids.add(event.EVENT_ID)
                matched_episode_ids.add(event.EPISODE_ID)
    if not matched_parts:
        empty = observations.iloc[0:0].copy()
        empty["concurrent_event_count"] = pd.Series(dtype="int64")
        return empty, matched_event_ids, matched_episode_ids
    matched = pd.concat(matched_parts, ignore_index=True)
    matched = matched.drop_duplicates(["GEOID", "run_start_time_utc"])
    return matched, matched_event_ids, matched_episode_ids


def summarize_county_exposure(
    frame: pd.DataFrame,
    value_column: str,
) -> pd.DataFrame:
    if not {"GEOID", value_column}.issubset(frame):
        raise ValueError("county exposure input is missing required fields")
    working = frame[["GEOID", value_column]].copy()
    working[value_column] = pd.to_numeric(
        working[value_column],
        errors="coerce",
    )
    grouped = working.groupby("GEOID")[value_column]
    result = grouped.agg(
        substation_count="size",
        valid_substation_count="count",
        max_exposure="max",
        mean_exposure="mean",
    ).reset_index()
    result["valid_substation_fraction"] = (
        result["valid_substation_count"] / result["substation_count"]
    )
    return result


def build_composite_exposure(
    hazard_tables: Mapping[str, pd.DataFrame],
    minimum_hazard_count: int | None = None,
    exposure_column: str = "max_exposure",
) -> pd.DataFrame:
    if not hazard_tables:
        raise ValueError("at least one hazard table is required")
    merged: pd.DataFrame | None = None
    rank_columns = []
    for hazard, table in hazard_tables.items():
        required = {"GEOID", exposure_column}
        if not required.issubset(table):
            raise ValueError(f"{hazard} county exposure fields are missing")
        column = f"{hazard}_exposure_rank"
        selected = table[["GEOID", exposure_column]].rename(
            columns={exposure_column: column}
        )
        available = selected[column].notna()
        values = selected.loc[available, column].to_numpy(dtype=float)
        selected[column] = float("nan")
        if len(values):
            selected.loc[available, column] = rank_with_tolerance(values) / len(values)
        rank_columns.append(column)
        merged = (
            selected
            if merged is None
            else merged.merge(selected, on="GEOID", how="outer")
        )
    assert merged is not None
    merged["hazard_count"] = merged[rank_columns].notna().sum(axis=1)
    required_count = (
        len(rank_columns)
        if minimum_hazard_count is None
        else minimum_hazard_count
    )
    if not 1 <= required_count <= len(rank_columns):
        raise ValueError("minimum hazard count is outside the valid range")
    merged["composite_eligible"] = merged["hazard_count"].ge(required_count)
    merged["multi_hazard_score"] = (
        merged[rank_columns]
        .mean(axis=1)
        .where(merged["composite_eligible"])
    )
    return merged


def benjamini_hochberg(p_values: Sequence[float]) -> np.ndarray:
    values = np.asarray(p_values, dtype=float)
    if values.ndim != 1:
        raise ValueError("p-values must be one-dimensional")
    if np.any((values < 0) | (values > 1)):
        raise ValueError("p-values must be from zero to one")
    result = np.full(len(values), np.nan)
    valid = np.flatnonzero(~np.isnan(values))
    if not len(valid):
        return result
    order = valid[np.argsort(values[valid])]
    ranked = values[order] * len(valid) / np.arange(1, len(valid) + 1)
    adjusted = np.minimum.accumulate(ranked[::-1])[::-1]
    result[order] = np.minimum(adjusted, 1)
    return result


def rank_with_tolerance(values: Sequence[float]) -> np.ndarray:
    array = np.asarray(values, dtype=float)
    if array.ndim != 1:
        raise ValueError("rank values must be one-dimensional")
    if not np.isfinite(array).all():
        raise ValueError("rank values must be finite")
    order = np.argsort(array, kind="stable")
    ordered = array[order]
    ranks = np.empty(len(array), dtype=float)
    start = 0
    for stop in range(1, len(ordered) + 1):
        group_complete = stop == len(ordered) or not np.isclose(
            ordered[stop],
            ordered[start],
            rtol=NUMERIC_TIE_RTOL,
            atol=NUMERIC_TIE_ATOL,
        )
        if group_complete:
            average_rank = (start + 1 + stop) / 2
            ranks[order[start:stop]] = average_rank
            start = stop
    return ranks


def _tolerant_spearman(
    x: Sequence[float],
    y: Sequence[float],
):
    x_rank = rank_with_tolerance(x)
    y_rank = rank_with_tolerance(y)
    if np.unique(x_rank).size < 2 or np.unique(y_rank).size < 2:
        return None
    return spearmanr(x_rank, y_rank)


def association_status(
    modeled_values: Sequence[float],
    observed_values: Sequence[float],
) -> str:
    modeled_constant = np.unique(
        rank_with_tolerance(modeled_values)
    ).size < 2
    observed_constant = np.unique(
        rank_with_tolerance(observed_values)
    ).size < 2
    if modeled_constant and observed_constant:
        return "unevaluable_constant_modeled_and_observed_values"
    if modeled_constant:
        return "unevaluable_constant_modeled_value"
    if observed_constant:
        return "unevaluable_constant_observed_value"
    return "evaluated"


def blocked_permutation_spearman(
    x: Sequence[float],
    y: Sequence[float],
    blocks: Sequence[object],
    permutations: int = 999,
    seed: int = 0,
) -> tuple[float, float]:
    frame = pd.DataFrame({"x": x, "y": y, "block": blocks}).dropna()
    ordinary = _tolerant_spearman(frame["x"], frame["y"])
    if ordinary is None:
        return float("nan"), float("nan")
    x_rank = rank_with_tolerance(frame["x"])
    y_rank = pd.Series(
        rank_with_tolerance(frame["y"]),
        index=frame.index,
    )
    observed = float(ordinary.statistic)
    if not np.isfinite(observed):
        return float("nan"), float("nan")
    if permutations < 1:
        raise ValueError("permutations must be positive")
    rng = np.random.default_rng(seed)
    exceedances = 0
    for _ in range(permutations):
        permuted = y_rank.copy()
        for indices in frame.groupby("block").groups.values():
            values = permuted.loc[indices].to_numpy()
            permuted.loc[indices] = rng.permutation(values)
        statistic = float(spearmanr(x_rank, permuted).statistic)
        exceedances += abs(statistic) >= abs(observed)
    return observed, (exceedances + 1) / (permutations + 1)


def association_statistics(
    frame: pd.DataFrame,
    modeled_column: str,
    observed_column: str,
    block_column: str,
    permutations: int,
    seed: int,
) -> dict[str, float | int]:
    selected = frame[
        [modeled_column, observed_column, block_column]
    ].dropna()
    if len(selected) < 3:
        raise ValueError("association requires at least three complete rows")
    status = association_status(
        selected[modeled_column],
        selected[observed_column],
    )
    ordinary = _tolerant_spearman(
        selected[modeled_column],
        selected[observed_column],
    )
    blocked_rho, blocked_p = blocked_permutation_spearman(
        selected[modeled_column],
        selected[observed_column],
        selected[block_column],
        permutations=permutations,
        seed=seed,
    )
    return {
        "analysis_status": status,
        "complete_county_count": len(selected),
        "spearman_rho": (
            float("nan")
            if ordinary is None
            else float(ordinary.statistic)
        ),
        "ordinary_p_value": (
            float("nan")
            if ordinary is None
            else float(ordinary.pvalue)
        ),
        "state_blocked_permutation_rho": blocked_rho,
        "state_blocked_permutation_p_value": blocked_p,
        "permutation_count": permutations,
        "random_seed": seed,
    }


def hotspot_comparison(
    frame: pd.DataFrame,
    modeled_column: str,
    observed_column: str,
    fraction: float = 0.05,
) -> dict[str, float | int]:
    selected = frame[["GEOID", modeled_column, observed_column]].dropna()
    if selected.empty:
        raise ValueError("hotspot comparison has no complete rows")
    if not 0 < fraction <= 1:
        raise ValueError("hotspot fraction must be greater than zero and at most one")
    status = association_status(
        selected[modeled_column],
        selected[observed_column],
    )
    target = max(1, math.ceil(len(selected) * fraction))

    def tied_hotspots(column: str) -> set[str]:
        cutoff = selected[column].nlargest(target).min()
        values = selected[column]
        tied_or_above = values.gt(cutoff) | np.isclose(
            values,
            cutoff,
            rtol=NUMERIC_TIE_RTOL,
            atol=NUMERIC_TIE_ATOL,
        )
        return set(selected.loc[tied_or_above, "GEOID"])

    modeled = tied_hotspots(modeled_column)
    observed = tied_hotspots(observed_column)
    overlap = len(modeled & observed)
    union = len(modeled | observed)
    population = len(selected)
    return {
        "analysis_status": status,
        "population_count": population,
        "nominal_hotspot_count": target,
        "modeled_hotspot_count_with_ties": len(modeled),
        "observed_hotspot_count_with_ties": len(observed),
        "overlap_count": overlap,
        "jaccard": overlap / union,
        "null_expected_overlap": len(modeled) * len(observed) / population,
        "hypergeometric_p_value": float(
            hypergeom.sf(
                overlap - 1,
                population,
                len(modeled),
                len(observed),
            )
        ),
    }


def morans_i(
    values: Sequence[float],
    neighbors: Mapping[int, Sequence[int]],
    permutations: int = 999,
    seed: int = 0,
) -> tuple[float, float]:
    array = np.asarray(values, dtype=float)
    if np.isnan(array).any():
        raise ValueError("Moran values must not contain missing values")

    def statistic(candidate: np.ndarray) -> float:
        centered = candidate - candidate.mean()
        numerator = 0.0
        weight_sum = 0
        for index, adjacent in neighbors.items():
            for neighbor in adjacent:
                numerator += centered[index] * centered[neighbor]
                weight_sum += 1
        denominator = np.square(centered).sum()
        if not weight_sum or denominator == 0:
            return float("nan")
        return len(candidate) / weight_sum * numerator / denominator

    observed = statistic(array)
    if not np.isfinite(observed):
        return float("nan"), float("nan")
    rng = np.random.default_rng(seed)
    exceedances = 0
    for _ in range(permutations):
        permuted = statistic(rng.permutation(array))
        exceedances += abs(permuted) >= abs(observed) or np.isclose(
            abs(permuted),
            abs(observed),
            rtol=NUMERIC_TIE_RTOL,
            atol=NUMERIC_TIE_ATOL,
        )
    return observed, (exceedances + 1) / (permutations + 1)


def atomic_write_csv(frame: pd.DataFrame, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    descriptor, temporary_name = tempfile.mkstemp(
        dir=path.parent,
        prefix=f".{path.name}.",
        suffix=".tmp",
    )
    os.close(descriptor)
    temporary = Path(temporary_name)
    try:
        frame.to_csv(temporary, index=False)
        os.replace(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)


def atomic_write_json(payload: Mapping[str, object], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    descriptor, temporary_name = tempfile.mkstemp(
        dir=path.parent,
        prefix=f".{path.name}.",
        suffix=".tmp",
    )
    os.close(descriptor)
    temporary = Path(temporary_name)
    try:
        temporary.write_text(
            json.dumps(payload, indent=2, sort_keys=True) + "\n",
            encoding="utf-8",
        )
        os.replace(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)


def repository_source_state(
    project_root: Path,
    repository: str,
) -> dict[str, object]:
    if not repository.strip():
        raise ValueError("repository name must not be empty")
    try:
        commit = subprocess.run(
            ["git", "rev-parse", "HEAD"],
            cwd=project_root,
            check=True,
            capture_output=True,
            text=True,
        ).stdout.strip()
        status = subprocess.run(
            ["git", "status", "--porcelain"],
            cwd=project_root,
            check=True,
            capture_output=True,
            text=True,
        ).stdout
        tracked_diff = subprocess.run(
            ["git", "diff", "--binary", "HEAD"],
            cwd=project_root,
            check=True,
            capture_output=True,
        ).stdout
        untracked = subprocess.run(
            ["git", "ls-files", "--others", "--exclude-standard"],
            cwd=project_root,
            check=True,
            capture_output=True,
            text=True,
        ).stdout.splitlines()
    except (OSError, subprocess.CalledProcessError) as error:
        raise RuntimeError(
            f"cannot record {repository} source state at {project_root}"
        ) from error

    source_changes = sha256(tracked_diff)
    for relative_name in sorted(untracked):
        path = project_root / relative_name
        if path.suffix not in SOURCE_SUFFIXES or not path.is_file():
            continue
        source_changes.update(relative_name.encode("utf-8"))
        source_changes.update(b"\0")
        with path.open("rb") as source:
            for block in iter(lambda: source.read(1024 * 1024), b""):
                source_changes.update(block)
        source_changes.update(b"\n")

    return {
        "repository": repository,
        "git_commit": commit,
        "git_dirty": bool(status.strip()),
        "source_changes_sha256": source_changes.hexdigest(),
    }


def run_manifest(
    stage: str,
    configuration: Mapping[str, object],
    inputs: Sequence[Path],
    outputs: Sequence[Path],
    contract_identity: Mapping[str, object],
    consumer_state: Mapping[str, object],
    started_at: datetime,
    coverage_summary: Mapping[str, object],
    exclusions: Mapping[str, object],
) -> dict[str, object]:
    package_versions = {}
    for package in (
        "geopandas",
        "numpy",
        "pandas",
        "pyarrow",
        "scipy",
    ):
        try:
            package_versions[package] = version(package)
        except PackageNotFoundError:
            package_versions[package] = None
    return {
        "manifest_schema_version": "1.1.0",
        "stage": stage,
        "started_at_utc": started_at.astimezone(timezone.utc).isoformat(),
        "completed_at_utc": datetime.now(timezone.utc).isoformat(),
        "runtime": {
            "python_version": platform.python_version(),
            "platform": platform.platform(),
            "package_versions": package_versions,
        },
        "configuration": dict(configuration),
        "contract_identity": dict(contract_identity),
        "consumer_state": dict(consumer_state),
        "inputs": {
            str(path): {
                "size_bytes": path.stat().st_size,
                "sha256": sha256_file(path),
            }
            for path in inputs
        },
        "coverage_summary": dict(coverage_summary),
        "exclusions": dict(exclusions),
        "outputs": {
            str(path): {
                "size_bytes": path.stat().st_size,
                "sha256": sha256_file(path),
            }
            for path in outputs
        },
    }
