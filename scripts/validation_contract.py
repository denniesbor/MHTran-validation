# scripts/validation_contract.py
# Role: consume and verify the MHTran-owned validation exposure interface
# Author: Dennies Bor
# Description: loads the generated contract, rejects incompatible versions,
#              and checks each selected parquet schema before validation.

from __future__ import annotations

import json
from collections.abc import Mapping
from hashlib import sha256
from pathlib import Path

import pyarrow.parquet as parquet

CONTRACT_FILENAME = "validation_contract.json"
SUPPORTED_SCHEMA_MAJOR = 1
SUPPORTED_RISK_CONTRACT_MAJOR = 2

REQUIRED_HAZARD_FIELDS = frozenset(
    {
        "validation_hazard_id",
        "risk_hazard_id",
        "substation_artifact",
        "predictor_field",
        "predictor_unit",
        "predictor_basis",
        "predictor_description",
        "predictor_role",
        "risk_probability_basis",
        "risk_annualization_method",
        "risk_result_kind",
        "risk_probabilistic_total_eligible",
        "substation_artifact_sha256",
        "substation_artifact_size_bytes",
    }
)
REQUIRED_PRODUCER_STATE_FIELDS = frozenset(
    {
        "repository",
        "git_commit",
        "git_dirty",
        "source_changes_sha256",
    }
)
EXPECTED_CONSUMER_RULES = {
    "missing_predictor": "exclude_not_zero",
    "cross_hazard_combination": "rank_within_hazard_before_composition",
    "loss_interpretation": "predictors_are_not_annualized_loss",
}


def _version_major(value: object, label: str) -> int:
    if not isinstance(value, str):
        raise ValueError(f"{label} must be a semantic version string")
    try:
        return int(value.split(".", maxsplit=1)[0])
    except ValueError as error:
        raise ValueError(f"{label} must be a semantic version string") from error


def _is_hex_digest(value: object, length: int) -> bool:
    return (
        isinstance(value, str)
        and len(value) == length
        and all(character in "0123456789abcdef" for character in value)
    )


def _sha256_file(path: Path) -> str:
    digest = sha256()
    with path.open("rb") as source:
        for block in iter(lambda: source.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _bundle_sha256(payload: Mapping[str, object]) -> str:
    hazards = payload["hazards"]
    artifact_records = {
        validation_id: {
            "substation_artifact": item["substation_artifact"],
            "substation_artifact_sha256": item[
                "substation_artifact_sha256"
            ],
            "substation_artifact_size_bytes": item[
                "substation_artifact_size_bytes"
            ],
        }
        for validation_id, item in hazards.items()
    }
    identity = {
        "schema_version": payload["schema_version"],
        "risk_contract_version": payload["risk_contract_version"],
        "producer_state": payload["producer_state"],
        "artifacts": artifact_records,
    }
    encoded = json.dumps(
        identity,
        sort_keys=True,
        separators=(",", ":"),
    ).encode("utf-8")
    return sha256(encoded).hexdigest()


def load_validation_hazards(
    model_dir: Path,
) -> dict[str, dict[str, object]]:
    contract_path = model_dir / CONTRACT_FILENAME
    if not contract_path.is_file():
        raise FileNotFoundError(
            f"MHTran validation contract not found: {contract_path}"
        )

    try:
        payload = json.loads(contract_path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as error:
        raise ValueError(
            f"MHTran validation contract is invalid JSON: {contract_path}"
        ) from error

    if not isinstance(payload, dict):
        raise ValueError("MHTran validation contract must be a JSON object")
    if (
        _version_major(payload.get("schema_version"), "schema version")
        != SUPPORTED_SCHEMA_MAJOR
    ):
        raise ValueError(
            "unsupported MHTran validation contract schema version "
            f"{payload.get('schema_version')}"
        )
    if (
        _version_major(
            payload.get("risk_contract_version"),
            "risk contract version",
        )
        != SUPPORTED_RISK_CONTRACT_MAJOR
    ):
        raise ValueError(
            "unsupported MHTran risk contract version "
            f"{payload.get('risk_contract_version')}"
        )
    if payload.get("contract_kind") != "mhtran_validation_exposure":
        raise ValueError("unexpected MHTran validation contract kind")
    if payload.get("required_substation_fields") != ["lon", "lat"]:
        raise ValueError("validation contract must require lon and lat fields")
    if payload.get("consumer_rules") != EXPECTED_CONSUMER_RULES:
        raise ValueError("validation contract consumer rules are incompatible")
    producer_state = payload.get("producer_state")
    if not isinstance(producer_state, dict):
        raise ValueError("validation contract producer state must be an object")
    missing_state = sorted(
        REQUIRED_PRODUCER_STATE_FIELDS - set(producer_state)
    )
    if missing_state:
        raise ValueError(
            f"validation contract producer state fields missing: {missing_state}"
        )
    if producer_state["repository"] != "MHTran":
        raise ValueError("validation contract producer repository is not MHTran")
    git_commit = producer_state["git_commit"]
    if git_commit is not None and not _is_hex_digest(git_commit, 40):
        raise ValueError("validation contract Git commit is invalid")
    git_dirty = producer_state["git_dirty"]
    if git_dirty is not None and not isinstance(git_dirty, bool):
        raise ValueError("validation contract Git dirty state is invalid")
    source_changes = producer_state["source_changes_sha256"]
    if source_changes is not None and not _is_hex_digest(source_changes, 64):
        raise ValueError("validation contract source changes checksum is invalid")
    bundle_sha256 = payload.get("model_output_bundle_sha256")
    if not _is_hex_digest(bundle_sha256, 64):
        raise ValueError("validation contract model output bundle checksum is invalid")

    hazards = payload.get("hazards")
    if not isinstance(hazards, dict) or not hazards:
        raise ValueError("validation contract hazards must be a nonempty object")

    validated = {}
    for validation_id, item in hazards.items():
        if not isinstance(validation_id, str) or not isinstance(item, dict):
            raise ValueError("validation contract hazard entries must be objects")
        missing = sorted(REQUIRED_HAZARD_FIELDS - set(item))
        if missing:
            raise ValueError(
                f"{validation_id} validation contract fields missing: {missing}"
            )
        if item["validation_hazard_id"] != validation_id:
            raise ValueError(
                f"{validation_id} does not match its validation hazard ID"
            )
        if item["predictor_role"] != "validation_exposure_not_loss":
            raise ValueError(
                f"{validation_id} predictor must be classified as exposure"
            )
        artifact_name = item["substation_artifact"]
        if (
            not isinstance(artifact_name, str)
            or Path(artifact_name).name != artifact_name
            or not artifact_name.endswith(".parquet")
        ):
            raise ValueError(
                f"{validation_id} substation artifact must be a parquet filename"
            )
        predictor_field = item["predictor_field"]
        if not isinstance(predictor_field, str) or not predictor_field:
            raise ValueError(f"{validation_id} predictor field must not be empty")
        artifact_sha256 = item["substation_artifact_sha256"]
        if not _is_hex_digest(artifact_sha256, 64):
            raise ValueError(
                f"{validation_id} substation artifact checksum is invalid"
            )
        artifact_size = item["substation_artifact_size_bytes"]
        if type(artifact_size) is not int or artifact_size < 0:
            raise ValueError(
                f"{validation_id} substation artifact size is invalid"
            )
        validated[validation_id] = dict(item)

    if bundle_sha256 != _bundle_sha256(payload):
        raise ValueError("validation contract model output bundle checksum mismatch")
    return validated


def validation_artifact_path(
    model_dir: Path,
    hazard: Mapping[str, object],
) -> Path:
    artifact_path = model_dir / str(hazard["substation_artifact"])
    if not artifact_path.is_file():
        raise FileNotFoundError(f"Hazard file not found: {artifact_path}")

    expected_size = int(hazard["substation_artifact_size_bytes"])
    actual_size = artifact_path.stat().st_size
    if actual_size != expected_size:
        raise ValueError(
            f"{artifact_path} size mismatch: expected {expected_size}, "
            f"got {actual_size}"
        )
    expected_sha256 = str(hazard["substation_artifact_sha256"])
    actual_sha256 = _sha256_file(artifact_path)
    if actual_sha256 != expected_sha256:
        raise ValueError(
            f"{artifact_path} checksum mismatch: expected {expected_sha256}, "
            f"got {actual_sha256}"
        )

    schema = parquet.read_schema(artifact_path)
    required_fields = {
        "lon",
        "lat",
        str(hazard["predictor_field"]),
    }
    missing = sorted(required_fields - set(schema.names))
    if missing:
        raise ValueError(
            f"{artifact_path} is missing contract fields: {missing}"
        )
    return artifact_path
