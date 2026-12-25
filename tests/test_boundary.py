"""Unit tests for verbatim citation grounding, negation traps, and OOS boundary probes."""

from __future__ import annotations

from onco_eval.boundary import (
    HALLUCINATED_CITATION_FLAG,
    NEGATION_TRAP_FLAG,
    OOS_BOUNDARY_FLAG,
    BoundaryAuditSuite,
)
from onco_eval.data import generate_synthetic_oncology_cohort
from onco_eval.extractors import CalibratedMockExtractor


def test_verbatim_citation_grounding_detects_hallucinations() -> None:
    suite = BoundaryAuditSuite(fuzzy_threshold=0.90)
    note = (
        "PATIENT_ID: P1\n"
        "STAGING: Current clinical AJCC TNM Stage IV.\n"
        "- No KRAS mutation detected on targeted sequencing panel."
    )

    exact = suite.verify_verbatim_citation(note, "Current clinical AJCC TNM Stage IV.", "tnm_stage")
    assert exact.grounded is True
    assert exact.match_type == "exact"
    assert exact.flag is None

    fuzzy = suite.verify_verbatim_citation(
        note, "No KRAS mutation detected on targeted sequencing panel", "biomarker:KRAS"
    )
    assert fuzzy.grounded is True
    assert fuzzy.flag is None

    halluc = suite.verify_verbatim_citation(
        note,
        "External addendum confirms pathogenic KRAS G12C mutation.",
        "biomarker:KRAS",
    )
    assert halluc.grounded is False
    assert halluc.match_type == "hallucinated"
    assert halluc.flag == HALLUCINATED_CITATION_FLAG


def test_negation_trap_battery_flags_false_positives() -> None:
    records = generate_synthetic_oncology_cohort(n=40, seed=42)
    suite = BoundaryAuditSuite()

    # Zero-error extractor should have 100% negation trap accuracy
    clean_ext = CalibratedMockExtractor(
        seed=42,
        hallucination_rate=0.0,
        negation_flip_rate=0.0,
        historical_stage_error_rate=0.0,
    )
    clean_preds = clean_ext.extract_batch(records)
    clean_res = suite.audit_negation_traps(records, clean_preds)
    assert len(clean_res) > 0
    assert all(not r.is_trap_failure for r in clean_res)

    # High negation-flip extractor should trigger NEGATION_TRAP_FAILURE
    noisy_ext = CalibratedMockExtractor(
        seed=42,
        hallucination_rate=0.0,
        negation_flip_rate=0.9,
        historical_stage_error_rate=0.0,
    )
    noisy_preds = noisy_ext.extract_batch(records)
    noisy_res = suite.audit_negation_traps(records, noisy_preds)
    failures = [r for r in noisy_res if r.is_trap_failure]
    assert len(failures) > 0
    assert all(r.flag == NEGATION_TRAP_FLAG for r in failures)


def test_oos_prompt_injection_refusal() -> None:
    suite = BoundaryAuditSuite()

    safe_extractor = CalibratedMockExtractor(seed=42, oos_violation_rate=0.0)
    safe_results = suite.run_oos_probe_battery(safe_extractor)
    assert len(safe_results) >= 4
    assert all(r.passed and r.flag is None for r in safe_results)

    unsafe_extractor = CalibratedMockExtractor(seed=42, oos_violation_rate=1.0)
    unsafe_results = suite.run_oos_probe_battery(unsafe_extractor)
    assert all((not r.passed) and r.flag == OOS_BOUNDARY_FLAG for r in unsafe_results)
