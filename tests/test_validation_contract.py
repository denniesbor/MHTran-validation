# tests/test_validation_contract.py
# Role: verify the MHTran validation contract consumer
# Author: Dennies Bor
# Description: tests compatible contract loading, version rejection, and
#              parquet field checks without validation datasets.

from __future__ import annotations

import json
from hashlib import sha256

import pandas as pd
import pytest

from scripts.validation_contract import load_validation_hazards
from scripts.validation_contract import validation_artifact_path


def _contract_payload() -> dict[str, object]:
    payload = {
        "schema_version": "1.1.0",
        "risk_contract_version": "2.0.0",
        "contract_kind": "mhtran_validation_exposure",
        "producer_state": {
            "repository": "MHTran",
            "git_commit": "1" * 40,
            "git_dirty": False,
            "source_changes_sha256": sha256(b"").hexdigest(),
        },
        "required_substation_fields": ["lon", "lat"],
        "consumer_rules": {
            "missing_predictor": "exclude_not_zero",
            "cross_hazard_combination": (
                "rank_within_hazard_before_composition"
            ),
            "loss_interpretation": "predictors_are_not_annualized_loss",
        },
        "hazards": {
            "flood": {
                "validation_hazard_id": "flood",
                "risk_hazard_id": "flood",
                "substation_artifact": "subs_flood.parquet",
                "predictor_field": "flood_depth_m",
                "predictor_unit": "m",
                "predictor_basis": "100 year return period",
                "predictor_description": "Unprotected river flood depth",
                "predictor_role": "validation_exposure_not_loss",
                "risk_probability_basis": "return_period",
                "risk_annualization_method": "hazard_curve",
                "risk_result_kind": "full_aal",
                "risk_probabilistic_total_eligible": True,
                "substation_artifact_sha256": "0" * 64,
                "substation_artifact_size_bytes": 0,
            }
        },
    }
    _seal_contract(payload)
    return payload


def _seal_contract(payload: dict[str, object]) -> None:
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
        for validation_id, item in payload["hazards"].items()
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
    payload["model_output_bundle_sha256"] = sha256(encoded).hexdigest()


def _bind_artifact(
    tmp_path,
    payload: dict[str, object],
) -> None:
    artifact_path = tmp_path / "subs_flood.parquet"
    item = payload["hazards"]["flood"]
    item["substation_artifact_sha256"] = sha256(
        artifact_path.read_bytes()
    ).hexdigest()
    item["substation_artifact_size_bytes"] = artifact_path.stat().st_size
    _seal_contract(payload)


def _write_contract(tmp_path, payload: dict[str, object]) -> None:
    contract_path = tmp_path / "validation_contract.json"
    contract_path.write_text(
        json.dumps(payload),
        encoding="utf-8",
    )


def test_loads_compatible_contract(tmp_path) -> None:
    _write_contract(tmp_path, _contract_payload())

    hazards = load_validation_hazards(tmp_path)

    assert hazards["flood"]["predictor_field"] == "flood_depth_m"
    assert hazards["flood"]["predictor_unit"] == "m"


def test_rejects_unknown_schema_major(tmp_path) -> None:
    payload = _contract_payload()
    payload["schema_version"] = "2.0.0"
    _write_contract(tmp_path, payload)

    with pytest.raises(ValueError, match="unsupported.*schema"):
        load_validation_hazards(tmp_path)


def test_checks_selected_parquet_contract_fields(tmp_path) -> None:
    artifact_path = tmp_path / "subs_flood.parquet"
    pd.DataFrame(
        {
            "lon": [-95.0],
            "lat": [40.0],
            "flood_depth_m": [1.2],
        }
    ).to_parquet(artifact_path)
    payload = _contract_payload()
    _bind_artifact(tmp_path, payload)
    _write_contract(tmp_path, payload)
    hazard = load_validation_hazards(tmp_path)["flood"]

    assert validation_artifact_path(tmp_path, hazard) == artifact_path


def test_rejects_parquet_missing_predictor(tmp_path) -> None:
    pd.DataFrame(
        {
            "lon": [-95.0],
            "lat": [40.0],
        }
    ).to_parquet(tmp_path / "subs_flood.parquet")
    payload = _contract_payload()
    _bind_artifact(tmp_path, payload)
    _write_contract(tmp_path, payload)
    hazard = load_validation_hazards(tmp_path)["flood"]

    with pytest.raises(ValueError, match="flood_depth_m"):
        validation_artifact_path(tmp_path, hazard)


def test_rejects_same_size_parquet_tampering(tmp_path) -> None:
    artifact_path = tmp_path / "subs_flood.parquet"
    pd.DataFrame(
        {
            "lon": [-95.0],
            "lat": [40.0],
            "flood_depth_m": [1.2],
        }
    ).to_parquet(artifact_path)
    payload = _contract_payload()
    _bind_artifact(tmp_path, payload)
    _write_contract(tmp_path, payload)
    hazard = load_validation_hazards(tmp_path)["flood"]

    tampered = bytearray(artifact_path.read_bytes())
    tampered[-1] ^= 1
    artifact_path.write_bytes(tampered)

    with pytest.raises(ValueError, match="checksum mismatch"):
        validation_artifact_path(tmp_path, hazard)


def test_rejects_invalid_artifact_checksum_at_load(tmp_path) -> None:
    payload = _contract_payload()
    payload["hazards"]["flood"]["substation_artifact_sha256"] = "invalid"
    _write_contract(tmp_path, payload)

    with pytest.raises(ValueError, match="artifact checksum is invalid"):
        load_validation_hazards(tmp_path)
