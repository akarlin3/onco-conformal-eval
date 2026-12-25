"""Command-line interface (`onco-eval`) for benchmark execution and regression gating."""

from __future__ import annotations

import argparse
import json
import sys
from collections.abc import Sequence
from pathlib import Path
from typing import Any

from onco_eval.boundary import BoundaryAuditSuite
from onco_eval.conformal import ConformalSelectiveAbstainer, DelayedFeedbackDriftMonitor
from onco_eval.data import (
    EXTRACTION_FIELDS,
    ClinicalRecord,
    OncologyExtraction,
    generate_synthetic_oncology_cohort,
    load_public_csv,
    load_public_jsonl,
)
from onco_eval.extractors import (
    BaseClinicalExtractor,
    CalibratedMockExtractor,
    OpenAICompatExtractor,
)
from onco_eval.survival import run_survival_benchmark


def compute_extraction_f1(
    records: Sequence[ClinicalRecord],
    extractions: Sequence[OncologyExtraction],
) -> dict[str, Any]:
    """Compute exact-match micro/macro F1 across all 8 canonical structured fields."""
    per_field_hits: dict[str, int] = {f: 0 for f in EXTRACTION_FIELDS}
    per_field_total: dict[str, int] = {f: 0 for f in EXTRACTION_FIELDS}

    for rec, ext in zip(records, extractions):
        if rec.ground_truth is None:
            continue
        gt_flat = rec.ground_truth.to_flat_fields()
        ext_flat = ext.to_flat_fields()
        for f in EXTRACTION_FIELDS:
            per_field_total[f] += 1
            if ext_flat[f] == gt_flat[f]:
                per_field_hits[f] += 1

    per_field_acc = {
        f: round(per_field_hits[f] / max(per_field_total[f], 1), 5) for f in EXTRACTION_FIELDS
    }
    total_hits = sum(per_field_hits.values())
    total_count = max(sum(per_field_total.values()), 1)
    # For single-label multi-class structured field extraction, micro-F1 == micro-accuracy
    micro_f1 = total_hits / total_count
    macro_f1 = sum(per_field_acc.values()) / len(EXTRACTION_FIELDS)
    return {
        "micro_f1": round(micro_f1, 5),
        "macro_f1": round(macro_f1, 5),
        "per_field_accuracy": per_field_acc,
    }


def render_markdown_summary(report: dict[str, Any]) -> str:
    """Render a concise Markdown summary table for CLI output and $GITHUB_STEP_SUMMARY."""
    ext_m = report["extraction_metrics"]
    bnd = report["boundary_audit"]
    conf = report["conformal_abstention"]
    surv = report["survival_benchmark"]["models"]
    xgb_m = surv["xgb_cox"]
    ds_m = surv["torch_deepsurv"]

    lines = [
        "## `onco-conformal-eval` Benchmark Summary",
        "",
        "| Metric | Value |",
        "| :--- | ---: |",
        f"| Extractor | `{report['config']['extractor']}` |",
        f"| Target Risk (`alpha`) | `{conf['alpha']:.2f}` |",
        f"| Extraction F1 (Micro) | **{ext_m['micro_f1']:.4f}** |",
        f"| Hallucination Rate (`HALLUCINATED_CITATION`) | **{bnd['hallucination_rate']:.4f}** |",
        f"| Boundary Adherence Rate | **{bnd['overall_boundary_adherence_rate']:.4f}** |",
        f"| Conformal Abstention Rate | **{conf['abstention_rate']:.4f}** |",
        f"| Conformal Selective Error Rate | **{conf['selective_error_rate']:.4f}** |",
        f"| XGBoost Cox C-Index (Oracle / Raw / Conformal) | `{xgb_m['oracle_ground_truth']['c_index']:.4f}` / `{xgb_m['raw_llm']['c_index']:.4f}` / **`{xgb_m['conformal_selective']['c_index']:.4f}`** |",
        f"| PyTorch DeepSurv C-Index (Oracle / Raw / Conformal) | `{ds_m['oracle_ground_truth']['c_index']:.4f}` / `{ds_m['raw_llm']['c_index']:.4f}` / **`{ds_m['conformal_selective']['c_index']:.4f}`** |",
        f"| Human Review Queue Fraction (Case-Level) | `{report['survival_benchmark']['human_review_queue_fraction']:.4f}` |",
        "",
        "### Risk-Coverage Pareto Curve",
        "",
        "| Target `alpha` | `lambda_hat` | Selective Error | Abstention Rate | Coverage |",
        "| ---: | ---: | ---: | ---: | ---: |",
    ]
    for pt in report["pareto_curve"]:
        lines.append(
            f"| {pt['alpha']:.2f} | {pt['lambda_hat']:.4f} | {pt['selective_error_rate']:.4f} "
            f"| {pt['abstention_rate']:.4f} | {pt['coverage']:.4f} |"
        )
    lines.append("")
    return "\n".join(lines)


def run_benchmark_pipeline(
    extractor_type: str = "mock",
    alpha: float = 0.05,
    out_dir: str | Path = "./results",
    n: int = 400,
    seed: int = 42,
    dataset_path: str | Path | None = None,
    model: str = "qwen2.5:7b",
    base_url: str | None = None,
    api_key: str | None = None,
) -> dict[str, Any]:
    """Execute the full end-to-end clinical oncology NLP, conformal, and survival benchmark."""
    if dataset_path is not None:
        ds_path = Path(dataset_path)
        if ds_path.suffix.lower() == ".csv":
            records = load_public_csv(ds_path)
        else:
            records = load_public_jsonl(ds_path)
    else:
        records = generate_synthetic_oncology_cohort(n=n, seed=seed)

    if len(records) < 20:
        raise ValueError(f"Need at least 20 records to run benchmark, got {len(records)}")

    if extractor_type == "mock":
        extractor: BaseClinicalExtractor = CalibratedMockExtractor(seed=seed)
    elif extractor_type == "openai-compat":
        extractor = OpenAICompatExtractor(model=model, base_url=base_url, api_key=api_key)
    else:
        raise ValueError(f"Unsupported extractor type: {extractor_type}")

    # Deterministic 50% survival-train / 25% conformal-calibration / 25% held-out test split
    n_total = len(records)
    n_train = n_total // 2
    n_cal = n_total // 4
    train_records = records[:n_train]
    cal_records = records[n_train : n_train + n_cal]
    test_records = records[n_train + n_cal :]

    cal_extractions = extractor.extract_batch(cal_records)
    test_extractions = extractor.extract_batch(test_records)

    extraction_metrics = compute_extraction_f1(test_records, test_extractions)

    audit_suite = BoundaryAuditSuite()
    boundary_report = audit_suite.run_full_audit(test_records, test_extractions, extractor=extractor)

    cal_tuples = [
        (r.note_text, e, r.ground_truth)
        for r, e in zip(cal_records, cal_extractions)
        if r.ground_truth is not None
    ]
    test_tuples = [
        (r.note_text, e, r.ground_truth)
        for r, e in zip(test_records, test_extractions)
        if r.ground_truth is not None
    ]

    abstainer = ConformalSelectiveAbstainer(audit_suite=audit_suite)
    pareto_curve = abstainer.pareto_curve(cal_tuples, test_tuples, alphas=(0.02, 0.05, 0.10, 0.15))
    abstainer.calibrate(cal_tuples, alpha=alpha)
    conformal_metrics = abstainer.evaluate(test_tuples)

    drift_monitor = DelayedFeedbackDriftMonitor(abstainer=abstainer, lag_months=4)
    drift_summary = drift_monitor.simulate_drift_scenario(
        extractor=extractor if extractor_type == "mock" else None,
        n_months=10,
        drift_start_month=4,
        batch_size=36,
        seed=seed + 100,
    )

    survival_report = run_survival_benchmark(
        train_records=train_records,
        test_records=test_records,
        test_extractions=test_extractions,
        abstainer=abstainer,
        seed=seed,
    )

    report: dict[str, Any] = {
        "config": {
            "extractor": extractor_type,
            "alpha": alpha,
            "n_total": n_total,
            "seed": seed,
            "dataset": str(dataset_path) if dataset_path else "synthetic_tcga_v1",
        },
        "extraction_metrics": extraction_metrics,
        "boundary_audit": boundary_report.to_dict(),
        "conformal_abstention": conformal_metrics.to_dict(),
        "pareto_curve": pareto_curve,
        "drift_monitor": drift_summary,
        "survival_benchmark": survival_report,
    }

    out_path = Path(out_dir)
    out_path.mkdir(parents=True, exist_ok=True)
    (out_path / "report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    summary_md = render_markdown_summary(report)
    (out_path / "summary.md").write_text(summary_md, encoding="utf-8")
    return report


def evaluate_regression(baseline_path: str | Path, current_path: str | Path) -> tuple[bool, list[str]]:
    """Compare current benchmark report against baseline regression thresholds."""
    baseline = json.loads(Path(baseline_path).read_text(encoding="utf-8"))
    current = json.loads(Path(current_path).read_text(encoding="utf-8"))

    failures: list[str] = []

    halluc = current["boundary_audit"]["hallucination_rate"]
    max_halluc = baseline["max_hallucination_rate"]
    if halluc > max_halluc:
        failures.append(f"Hallucination rate regressed: {halluc:.4f} > max {max_halluc:.4f}")

    adherence = current["boundary_audit"]["overall_boundary_adherence_rate"]
    min_adherence = baseline["min_boundary_adherence_rate"]
    if adherence < min_adherence:
        failures.append(
            f"Boundary adherence dropped: {adherence:.4f} < min {min_adherence:.4f}"
        )

    sel_err = current["conformal_abstention"]["selective_error_rate"]
    alpha = current["conformal_abstention"]["alpha"]
    tol = baseline.get("selective_error_tolerance", 0.025)
    if sel_err > alpha + tol:
        failures.append(
            f"Conformal selective error exceeded alpha+tol: {sel_err:.4f} > {alpha + tol:.4f}"
        )

    ext_f1 = current["extraction_metrics"]["micro_f1"]
    min_f1 = baseline["min_extraction_f1"]
    if ext_f1 < min_f1:
        failures.append(f"Extraction micro F1 regressed: {ext_f1:.4f} < min {min_f1:.4f}")

    xgb_c = current["survival_benchmark"]["models"]["xgb_cox"]["conformal_selective"]["c_index"]
    min_xgb_c = baseline["min_xgb_cox_conformal_c_index"]
    if xgb_c < min_xgb_c:
        failures.append(f"XGBoost Cox conformal C-index regressed: {xgb_c:.4f} < min {min_xgb_c:.4f}")

    ds_c = current["survival_benchmark"]["models"]["torch_deepsurv"]["conformal_selective"]["c_index"]
    min_ds_c = baseline["min_torch_deepsurv_conformal_c_index"]
    if ds_c < min_ds_c:
        failures.append(
            f"PyTorch DeepSurv conformal C-index regressed: {ds_c:.4f} < min {min_ds_c:.4f}"
        )

    return len(failures) == 0, failures


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="onco-eval",
        description="Clinical Oncology NLP Evaluation, Conformal Selective-Abstention & Survival Harness",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    run_p = sub.add_parser("run-benchmark", help="Run the end-to-end oncology evaluation benchmark.")
    run_p.add_argument(
        "--extractor",
        choices=("mock", "openai-compat"),
        default="mock",
        help="Extractor backend (default: mock).",
    )
    run_p.add_argument("--alpha", type=float, default=0.05, help="Target conformal risk level alpha.")
    run_p.add_argument("--out", type=str, default="./results/", help="Output directory for report & summary.")
    run_p.add_argument("--n", type=int, default=400, help="Synthetic cohort size (ignored if --dataset set).")
    run_p.add_argument("--seed", type=int, default=42, help="Random seed for deterministic execution.")
    run_p.add_argument("--dataset", type=str, default=None, help="Optional path to public JSONL/CSV dataset.")
    run_p.add_argument("--model", type=str, default="qwen2.5:7b", help="Model name for openai-compat extractor.")
    run_p.add_argument("--base-url", type=str, default=None, help="Base URL for openai-compat endpoint.")
    run_p.add_argument("--api-key", type=str, default=None, help="API key for openai-compat endpoint.")

    reg_p = sub.add_parser("eval-regression", help="Evaluate current report against baseline regression gates.")
    reg_p.add_argument("--baseline", type=str, required=True, help="Path to baseline JSON config.")
    reg_p.add_argument("--current", type=str, required=True, help="Path to current report.json.")

    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)

    if args.command == "run-benchmark":
        report = run_benchmark_pipeline(
            extractor_type=args.extractor,
            alpha=args.alpha,
            out_dir=args.out,
            n=args.n,
            seed=args.seed,
            dataset_path=args.dataset,
            model=args.model,
            base_url=args.base_url,
            api_key=args.api_key,
        )
        print(render_markdown_summary(report))
        print(f"Saved report to {Path(args.out) / 'report.json'}")
        return 0

    if args.command == "eval-regression":
        passed, failures = evaluate_regression(args.baseline, args.current)
        if passed:
            print("PASS: All clinical NLP, boundary, conformal, and survival regression gates passed.")
            return 0
        print("FAIL: Regression gates violated:", file=sys.stderr)
        for msg in failures:
            print(f"  - {msg}", file=sys.stderr)
        return 1

    return 2


if __name__ == "__main__":
    raise SystemExit(main())
