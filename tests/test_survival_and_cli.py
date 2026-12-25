"""Unit tests for XGBoost Cox-PH, PyTorch DeepSurv, and CLI benchmark/regression gates."""

from __future__ import annotations

import json
from pathlib import Path

from onco_eval.cli import main as cli_main
from onco_eval.conformal import ConformalSelectiveAbstainer
from onco_eval.data import generate_synthetic_oncology_cohort
from onco_eval.extractors import CalibratedMockExtractor
from onco_eval.survival import (
    TorchDeepSurvModel,
    XGBoostCoxModel,
    build_survival_features,
    harrell_c_index,
    run_survival_benchmark,
)


def test_xgboost_and_torch_deepsurv_smoke() -> None:
    records = generate_synthetic_oncology_cohort(n=200, seed=42)
    train_recs, test_recs = records[:140], records[140:]
    train_gt = [r.ground_truth for r in train_recs if r.ground_truth is not None]
    test_gt = [r.ground_truth for r in test_recs if r.ground_truth is not None]

    X_train, t_train, e_train, _ = build_survival_features(train_recs, train_gt)
    X_test, t_test, e_test, _ = build_survival_features(test_recs, test_gt)

    xgb_m = XGBoostCoxModel(seed=42).fit(X_train, t_train, e_train)
    xgb_c = harrell_c_index(t_test, e_test, xgb_m.predict_log_risk(X_test))
    assert xgb_c > 0.65

    ds_m = TorchDeepSurvModel(seed=42, epochs=80).fit(X_train, t_train, e_train)
    ds_c = harrell_c_index(t_test, e_test, ds_m.predict_log_risk(X_test))
    assert ds_c > 0.65


def test_survival_benchmark_three_regimes() -> None:
    records = generate_synthetic_oncology_cohort(n=400, seed=42)
    train_recs = records[:200]
    cal_recs = records[200:300]
    test_recs = records[300:]

    extractor = CalibratedMockExtractor(seed=42)
    cal_exts = extractor.extract_batch(cal_recs)
    test_exts = extractor.extract_batch(test_recs)

    abstainer = ConformalSelectiveAbstainer()
    cal_tuples = [
        (r.note_text, e, r.ground_truth)
        for r, e in zip(cal_recs, cal_exts)
        if r.ground_truth is not None
    ]
    abstainer.calibrate(cal_tuples, alpha=0.05)

    bench = run_survival_benchmark(train_recs, test_recs, test_exts, abstainer, seed=42)
    for model_key in ("xgb_cox", "torch_deepsurv"):
        regimes = bench["models"][model_key]
        assert regimes["oracle_ground_truth"]["c_index"] > 0.65
        assert regimes["conformal_selective"]["c_index"] >= regimes["raw_llm"]["c_index"] - 0.02
        assert 0.0 <= regimes["conformal_selective"]["integrated_brier_score"] <= 0.40


def test_cli_run_benchmark_and_eval_regression(tmp_path: Path) -> None:
    out_dir = tmp_path / "results"
    rc = cli_main(
        [
            "run-benchmark",
            "--extractor",
            "mock",
            "--alpha",
            "0.05",
            "--n",
            "240",
            "--seed",
            "42",
            "--out",
            str(out_dir),
        ]
    )
    assert rc == 0
    report_path = out_dir / "report.json"
    summary_path = out_dir / "summary.md"
    assert report_path.exists()
    assert summary_path.exists()

    report = json.loads(report_path.read_text(encoding="utf-8"))
    baseline_pass = {
        "max_hallucination_rate": report["boundary_audit"]["hallucination_rate"] + 0.02,
        "min_boundary_adherence_rate": report["boundary_audit"]["overall_boundary_adherence_rate"] - 0.02,
        "selective_error_tolerance": 0.025,
        "min_extraction_f1": report["extraction_metrics"]["micro_f1"] - 0.02,
        "min_xgb_cox_conformal_c_index": (
            report["survival_benchmark"]["models"]["xgb_cox"]["conformal_selective"]["c_index"] - 0.02
        ),
        "min_torch_deepsurv_conformal_c_index": (
            report["survival_benchmark"]["models"]["torch_deepsurv"]["conformal_selective"]["c_index"] - 0.02
        ),
    }
    pass_cfg = tmp_path / "baseline_pass.json"
    pass_cfg.write_text(json.dumps(baseline_pass), encoding="utf-8")
    assert cli_main(["eval-regression", "--baseline", str(pass_cfg), "--current", str(report_path)]) == 0

    # Strict baseline that must fail with non-zero exit code
    baseline_fail = dict(baseline_pass)
    baseline_fail["max_hallucination_rate"] = 0.0
    fail_cfg = tmp_path / "baseline_fail.json"
    fail_cfg.write_text(json.dumps(baseline_fail), encoding="utf-8")
    assert cli_main(["eval-regression", "--baseline", str(fail_cfg), "--current", str(report_path)]) == 1
