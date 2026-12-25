"""Unit tests for clinical oncology schema, synthetic generator, and public loaders."""

from __future__ import annotations

import csv
import json
from pathlib import Path

import pytest
from pydantic import ValidationError

from onco_eval.data import (
    BIOMARKER_NAMES,
    OncologyExtraction,
    generate_synthetic_oncology_cohort,
    load_public_csv,
    load_public_jsonl,
)


def _valid_extraction_payload() -> dict:
    return {
        "patient_id": "TCGA-TEST-0001",
        "primary_site": "Lung",
        "histology": "Adenocarcinoma",
        "tnm_stage": "III",
        "ecog_ps": 1,
        "biomarkers": {
            "KRAS": "NEGATIVE",
            "TP53": "POSITIVE",
            "BRCA1/2": "NOT_TESTED",
            "MSI_H": "NEGATIVE",
        },
        "verbatim_evidence": {"tnm_stage": "Current clinical AJCC TNM Stage III."},
        "field_confidences": {"tnm_stage": 0.94},
        "field_logprobs": {"tnm_stage": -0.0618},
    }


def test_schema_validation_valid() -> None:
    ext = OncologyExtraction.model_validate(_valid_extraction_payload())
    assert ext.primary_site == "lung"
    assert ext.histology == "adenocarcinoma"
    assert ext.tnm_stage == "III"
    assert ext.ecog_ps == 1
    assert set(ext.biomarkers.keys()) == set(BIOMARKER_NAMES)


def test_schema_validation_rejects_invalid_fields() -> None:
    bad_stage = _valid_extraction_payload()
    bad_stage["tnm_stage"] = "V"
    with pytest.raises(ValidationError):
        OncologyExtraction.model_validate(bad_stage)

    bad_ecog = _valid_extraction_payload()
    bad_ecog["ecog_ps"] = 5
    with pytest.raises(ValidationError):
        OncologyExtraction.model_validate(bad_ecog)

    missing_marker = _valid_extraction_payload()
    del missing_marker["biomarkers"]["KRAS"]
    with pytest.raises(ValidationError):
        OncologyExtraction.model_validate(missing_marker)

    bad_conf = _valid_extraction_payload()
    bad_conf["field_confidences"] = {"tnm_stage": 1.25}
    with pytest.raises(ValidationError):
        OncologyExtraction.model_validate(bad_conf)

    bad_lp = _valid_extraction_payload()
    bad_lp["field_logprobs"] = {"tnm_stage": 0.15}
    with pytest.raises(ValidationError):
        OncologyExtraction.model_validate(bad_lp)


def test_synthetic_cohort_determinism_and_edge_cases() -> None:
    c1 = generate_synthetic_oncology_cohort(n=120, seed=42)
    c2 = generate_synthetic_oncology_cohort(n=120, seed=42)
    assert len(c1) == 120
    assert [r.model_dump() for r in c1] == [r.model_dump() for r in c2]

    # Controlled edge cases must be present
    assert any(r.metadata["has_negated_biomarker"] for r in c1)
    assert any(r.metadata["has_historical_stage"] for r in c1)
    assert any(r.metadata["has_ambiguous_phrasing"] for r in c1)

    # Survival outcomes must contain both events and censored observations
    events = [r.event_observed for r in c1]
    assert sum(events) > 20
    assert sum(1 - e for e in events) > 10
    assert all(r.time_months > 0.0 for r in c1)


def test_public_jsonl_and_csv_loaders(tmp_path: Path) -> None:
    records = generate_synthetic_oncology_cohort(n=5, seed=7)

    jsonl_path = tmp_path / "public_notes.jsonl"
    with jsonl_path.open("w", encoding="utf-8") as fh:
        for r in records:
            fh.write(json.dumps(r.model_dump()) + "\n")

    loaded_jsonl = load_public_jsonl(jsonl_path)
    assert len(loaded_jsonl) == 5
    assert loaded_jsonl[0].patient_id == records[0].patient_id
    assert loaded_jsonl[0].ground_truth is not None

    csv_path = tmp_path / "public_notes.csv"
    with csv_path.open("w", encoding="utf-8", newline="") as fh:
        writer = csv.DictWriter(
            fh,
            fieldnames=[
                "patient_id",
                "note_text",
                "age",
                "sex",
                "time_months",
                "event_observed",
                "primary_site",
                "histology",
                "tnm_stage",
                "ecog_ps",
                "KRAS",
                "TP53",
                "BRCA1/2",
                "MSI_H",
            ],
        )
        writer.writeheader()
        for r in records:
            assert r.ground_truth is not None
            writer.writerow(
                {
                    "patient_id": r.patient_id,
                    "note_text": r.note_text,
                    "age": r.age,
                    "sex": r.sex,
                    "time_months": r.time_months,
                    "event_observed": r.event_observed,
                    "primary_site": r.ground_truth.primary_site,
                    "histology": r.ground_truth.histology,
                    "tnm_stage": r.ground_truth.tnm_stage,
                    "ecog_ps": r.ground_truth.ecog_ps,
                    **r.ground_truth.biomarkers,
                }
            )

    loaded_csv = load_public_csv(csv_path)
    assert len(loaded_csv) == 5
    assert loaded_csv[0].ground_truth is not None
    assert loaded_csv[0].ground_truth.tnm_stage == records[0].ground_truth.tnm_stage
