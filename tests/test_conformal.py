"""Unit tests for Conformal Risk Control selective abstention and delayed-feedback drift monitor."""

from __future__ import annotations

from onco_eval.conformal import ConformalSelectiveAbstainer, DelayedFeedbackDriftMonitor
from onco_eval.data import generate_synthetic_oncology_cohort
from onco_eval.extractors import CalibratedMockExtractor


def test_conformal_risk_guarantee_and_ungrounded_abstention() -> None:
    records = generate_synthetic_oncology_cohort(n=300, seed=42)
    extractor = CalibratedMockExtractor(seed=42)
    extractions = extractor.extract_batch(records)

    tuples = [
        (r.note_text, e, r.ground_truth)
        for r, e in zip(records, extractions)
        if r.ground_truth is not None
    ]
    cal_tuples = tuples[:150]
    test_tuples = tuples[150:]

    abstainer = ConformalSelectiveAbstainer()
    alpha = 0.05
    lam = abstainer.calibrate(cal_tuples, alpha=alpha)
    assert 0.0 <= lam < 1.0

    metrics = abstainer.evaluate(test_tuples)
    # Finite-sample conformal selective risk guarantee (alpha + small finite-sample tolerance)
    assert metrics.selective_error_rate <= alpha + 0.025
    # Raw error should be strictly higher than selective error
    assert metrics.selective_error_rate < metrics.raw_error_rate
    # 100% of ungrounded citations MUST be routed to ABSTAIN
    assert metrics.ungrounded_count > 0
    assert metrics.ungrounded_abstained_count == metrics.ungrounded_count


def test_pareto_curve_across_alphas() -> None:
    records = generate_synthetic_oncology_cohort(n=240, seed=42)
    extractor = CalibratedMockExtractor(seed=42)
    extractions = extractor.extract_batch(records)
    tuples = [
        (r.note_text, e, r.ground_truth)
        for r, e in zip(records, extractions)
        if r.ground_truth is not None
    ]
    cal_tuples, test_tuples = tuples[:120], tuples[120:]

    abstainer = ConformalSelectiveAbstainer()
    curve = abstainer.pareto_curve(cal_tuples, test_tuples, alphas=(0.02, 0.05, 0.10, 0.15))
    assert len(curve) == 4
    # Coverage should be non-decreasing as alpha relaxes from 0.02 to 0.15
    coverages = [pt["coverage"] for pt in curve]
    assert coverages[-1] >= coverages[0]


def test_delayed_feedback_drift_monitor_alerts() -> None:
    records = generate_synthetic_oncology_cohort(n=160, seed=42)
    extractor = CalibratedMockExtractor(seed=42)
    extractions = extractor.extract_batch(records)
    cal_tuples = [
        (r.note_text, e, r.ground_truth)
        for r, e in zip(records, extractions)
        if r.ground_truth is not None
    ]

    abstainer = ConformalSelectiveAbstainer()
    abstainer.calibrate(cal_tuples, alpha=0.05)

    monitor = DelayedFeedbackDriftMonitor(abstainer=abstainer, lag_months=4)
    summary = monitor.simulate_drift_scenario(
        extractor=extractor,
        n_months=10,
        drift_start_month=4,
        batch_size=36,
        seed=142,
    )

    assert summary["alerts_triggered"] > 0
    assert summary["first_alert_month"] is not None
    # Early label-free detection should fire at or shortly after drift_start_month (4),
    # BEFORE delayed labels from month 4 arrive at month 8!
    assert summary["first_alert_month"] < 4 + monitor.lag_months
    assert any(w["action"] in ("WIDEN_ABSTENTION", "RECALIBRATE") for w in summary["windows"][4:])
