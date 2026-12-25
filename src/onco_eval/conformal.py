"""Conformal Risk Control (CRC) selective abstention and delayed-feedback drift monitoring."""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import Any, Literal

import numpy as np
from scipy import stats

from onco_eval.boundary import BoundaryAuditSuite
from onco_eval.data import (
    EXTRACTION_FIELDS,
    ClinicalRecord,
    OncologyExtraction,
    generate_synthetic_oncology_cohort,
)
from onco_eval.extractors import BaseClinicalExtractor, CalibratedMockExtractor

SURVIVAL_CRITICAL_FIELDS: tuple[str, ...] = (
    "tnm_stage",
    "ecog_ps",
    "biomarker:KRAS",
    "biomarker:TP53",
    "biomarker:BRCA1/2",
    "biomarker:MSI_H",
)

DriftAction = Literal["OK", "WIDEN_ABSTENTION", "RECALIBRATE"]


def _monotone_binary_entropy(p: float) -> float:
    """Monotone uncertainty transform in [0, 1] peaking for p <= 0.5 and decreasing as p -> 1."""
    p_clip = min(max(p, 1e-6), 1.0 - 1e-6)
    if p_clip <= 0.5:
        return 1.0
    return float(-(p_clip * math.log2(p_clip) + (1.0 - p_clip) * math.log2(1.0 - p_clip)))


@dataclass
class FieldDecision:
    """Selective abstention decision for a single extracted field."""

    field: str
    value: Any
    nonconformity_score: float
    grounded: bool
    accepted: bool


@dataclass
class ExtractionAbstentionResult:
    """Selective abstention result across all fields of one clinical record."""

    patient_id: str
    decisions: dict[str, FieldDecision]
    accepted_fields: list[str]
    abstained_fields: list[str]
    all_critical_accepted: bool


@dataclass
class SelectiveEvalMetrics:
    """Evaluation metrics for conformal selective abstention."""

    alpha: float
    lambda_hat: float
    total_fields: int
    accepted_count: int
    abstained_count: int
    coverage: float
    abstention_rate: float
    selective_error_rate: float
    raw_error_rate: float
    ungrounded_count: int
    ungrounded_abstained_count: int

    def to_dict(self) -> dict[str, Any]:
        return {
            "alpha": round(self.alpha, 4),
            "lambda_hat": round(self.lambda_hat, 5),
            "total_fields": self.total_fields,
            "accepted_count": self.accepted_count,
            "abstained_count": self.abstained_count,
            "coverage": round(self.coverage, 5),
            "abstention_rate": round(self.abstention_rate, 5),
            "selective_error_rate": round(self.selective_error_rate, 5),
            "raw_error_rate": round(self.raw_error_rate, 5),
            "ungrounded_count": self.ungrounded_count,
            "ungrounded_abstained_count": self.ungrounded_abstained_count,
        }


class ConformalSelectiveAbstainer:
    """Conformal Risk Control (CRC) / split-conformal selective abstainer for clinical NLP.

    Solves for the conformal threshold `lambda_hat` guaranteeing that the selective error
    rate on non-abstained fields is bounded by `alpha` (e.g., 0.05) under exchangeability.
    Ungrounded extractions (flagged by `BoundaryAuditSuite`) receive maximal nonconformity
    score (1.0) and are automatically routed to `ABSTAIN`.
    """

    def __init__(
        self,
        audit_suite: BoundaryAuditSuite | None = None,
        confidence_weight: float = 0.70,
        entropy_weight: float = 0.30,
    ) -> None:
        self.audit_suite = audit_suite or BoundaryAuditSuite()
        self.confidence_weight = confidence_weight
        self.entropy_weight = entropy_weight
        self.alpha: float = 0.05
        self.lambda_hat: float = -1.0
        self.calibration_scores_: np.ndarray = np.array([], dtype=float)
        self.calibration_grounding_rate_: float = 1.0

    def compute_nonconformity_score(
        self,
        note_text: str,
        extraction: OncologyExtraction,
        field_name: str,
    ) -> tuple[float, bool]:
        """Compute composite nonconformity score in [0, 1] and grounding flag for one field."""
        if extraction.refusal_triggered:
            return 1.0, False

        evidence = extraction.verbatim_evidence.get(field_name, "")
        citation_check = self.audit_suite.verify_verbatim_citation(note_text, evidence, field_name)
        if not citation_check.grounded:
            return 1.0, False

        if field_name in extraction.field_confidences:
            conf = float(extraction.field_confidences[field_name])
        elif field_name in extraction.field_logprobs:
            conf = float(math.exp(extraction.field_logprobs[field_name]))
        else:
            conf = 0.5

        conf = min(max(conf, 1e-6), 1.0 - 1e-6)
        ent = _monotone_binary_entropy(conf)
        score = self.confidence_weight * (1.0 - conf) + self.entropy_weight * ent
        # Strictly < 1.0 for grounded fields so ungrounded (1.0) are always separated
        return round(min(max(score, 0.0), 0.9999), 6), True

    def calibrate(
        self,
        calibration_tuples: Sequence[tuple[str, OncologyExtraction, OncologyExtraction]],
        alpha: float = 0.05,
    ) -> float:
        """Solve for conformal risk control threshold `lambda_hat` on calibration tuples.

        Each tuple is `(note_text, extraction, ground_truth)`.
        Selects the largest `lambda < 1.0` such that the finite-sample conformal selective
        risk upper bound `(errors_accepted + 1) / (n_accepted + 1) <= alpha`.
        """
        if not (0.0 < alpha < 1.0):
            raise ValueError(f"alpha must be in (0, 1), got {alpha}")

        scores: list[float] = []
        errors: list[int] = []
        grounded_flags: list[bool] = []

        for note_text, ext, gt in calibration_tuples:
            ext_flat = ext.to_flat_fields()
            gt_flat = gt.to_flat_fields()
            for f_name in EXTRACTION_FIELDS:
                s, is_grounded = self.compute_nonconformity_score(note_text, ext, f_name)
                is_err = int(ext_flat[f_name] != gt_flat[f_name])
                scores.append(s)
                errors.append(is_err)
                grounded_flags.append(is_grounded)

        scores_arr = np.asarray(scores, dtype=float)
        errors_arr = np.asarray(errors, dtype=int)
        grounded_arr = np.asarray(grounded_flags, dtype=bool)

        self.alpha = alpha
        self.calibration_scores_ = scores_arr
        self.calibration_grounding_rate_ = (
            float(np.mean(grounded_arr)) if len(grounded_arr) > 0 else 1.0
        )

        # Candidate thresholds from grounded items only (strictly < 1.0)
        grounded_scores = scores_arr[grounded_arr]
        if len(grounded_scores) == 0:
            self.lambda_hat = -1.0
            return self.lambda_hat

        unique_candidates = np.unique(grounded_scores)
        chosen_lambda = -1.0
        # Search from largest threshold (max coverage) downward to find largest valid lambda
        for cand in unique_candidates[::-1]:
            accepted_mask = grounded_arr & (scores_arr <= cand)
            m = int(np.sum(accepted_mask))
            if m == 0:
                continue
            e = int(np.sum(errors_arr[accepted_mask]))
            # Finite-sample conformal selective risk upper bound
            crc_selective_bound = (e + 1.0) / (m + 1.0)
            if crc_selective_bound <= alpha:
                chosen_lambda = float(cand)
                break

        self.lambda_hat = chosen_lambda
        return self.lambda_hat

    def apply(
        self,
        note_text: str,
        extraction: OncologyExtraction,
        lambda_hat: float | None = None,
    ) -> ExtractionAbstentionResult:
        """Apply conformal selective abstention to a single extraction."""
        lam = self.lambda_hat if lambda_hat is None else lambda_hat
        flat = extraction.to_flat_fields()
        decisions: dict[str, FieldDecision] = {}
        accepted_fields: list[str] = []
        abstained_fields: list[str] = []

        for f_name in EXTRACTION_FIELDS:
            score, is_grounded = self.compute_nonconformity_score(note_text, extraction, f_name)
            accepted = bool(is_grounded and score <= lam and lam >= 0.0)
            decisions[f_name] = FieldDecision(
                field=f_name,
                value=flat[f_name],
                nonconformity_score=score,
                grounded=is_grounded,
                accepted=accepted,
            )
            if accepted:
                accepted_fields.append(f_name)
            else:
                abstained_fields.append(f_name)

        all_critical = all(decisions[f].accepted for f in SURVIVAL_CRITICAL_FIELDS)
        return ExtractionAbstentionResult(
            patient_id=extraction.patient_id,
            decisions=decisions,
            accepted_fields=accepted_fields,
            abstained_fields=abstained_fields,
            all_critical_accepted=all_critical,
        )

    def evaluate(
        self,
        eval_tuples: Sequence[tuple[str, OncologyExtraction, OncologyExtraction]],
        lambda_hat: float | None = None,
        alpha: float | None = None,
    ) -> SelectiveEvalMetrics:
        """Evaluate selective error rate, abstention rate, and coverage on held-out tuples."""
        lam = self.lambda_hat if lambda_hat is None else lambda_hat
        eff_alpha = self.alpha if alpha is None else alpha

        total = 0
        accepted = 0
        accepted_errors = 0
        raw_errors = 0
        ungrounded = 0
        ungrounded_abstained = 0

        for note_text, ext, gt in eval_tuples:
            res = self.apply(note_text, ext, lambda_hat=lam)
            gt_flat = gt.to_flat_fields()
            for f_name, dec in res.decisions.items():
                total += 1
                is_err = int(dec.value != gt_flat[f_name])
                raw_errors += is_err
                if not dec.grounded:
                    ungrounded += 1
                    if not dec.accepted:
                        ungrounded_abstained += 1
                if dec.accepted:
                    accepted += 1
                    accepted_errors += is_err

        abstained = total - accepted
        coverage = accepted / total if total else 0.0
        abstention_rate = abstained / total if total else 1.0
        selective_err = accepted_errors / accepted if accepted else 0.0
        raw_err = raw_errors / total if total else 0.0

        return SelectiveEvalMetrics(
            alpha=eff_alpha,
            lambda_hat=lam,
            total_fields=total,
            accepted_count=accepted,
            abstained_count=abstained,
            coverage=coverage,
            abstention_rate=abstention_rate,
            selective_error_rate=selective_err,
            raw_error_rate=raw_err,
            ungrounded_count=ungrounded,
            ungrounded_abstained_count=ungrounded_abstained,
        )

    def pareto_curve(
        self,
        calibration_tuples: Sequence[tuple[str, OncologyExtraction, OncologyExtraction]],
        eval_tuples: Sequence[tuple[str, OncologyExtraction, OncologyExtraction]],
        alphas: Sequence[float] = (0.02, 0.05, 0.10, 0.15),
    ) -> list[dict[str, Any]]:
        """Compute the Risk-Coverage Pareto Curve across target risk levels `alphas`."""
        curve: list[dict[str, Any]] = []
        saved_alpha = self.alpha
        saved_lambda = self.lambda_hat
        for target_alpha in alphas:
            lam = self.calibrate(calibration_tuples, alpha=float(target_alpha))
            metrics = self.evaluate(eval_tuples, lambda_hat=lam, alpha=float(target_alpha))
            curve.append(metrics.to_dict())
        self.alpha = saved_alpha
        self.lambda_hat = saved_lambda
        return curve


@dataclass
class DriftWindowStatus:
    """Monitoring snapshot for one deployment month under delayed outcome feedback."""

    month: int
    n_records: int
    template_version: str
    online_mean_nonconformity: float
    ks_statistic: float
    score_shift_z: float
    grounding_failure_rate: float
    online_abstention_rate: float
    delayed_selective_error_rate: float | None
    delayed_labels_from_month: int | None
    action: DriftAction
    reasons: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return {
            "month": self.month,
            "n_records": self.n_records,
            "template_version": self.template_version,
            "online_mean_nonconformity": round(self.online_mean_nonconformity, 5),
            "ks_statistic": round(self.ks_statistic, 5),
            "score_shift_z": round(self.score_shift_z, 4),
            "grounding_failure_rate": round(self.grounding_failure_rate, 5),
            "online_abstention_rate": round(self.online_abstention_rate, 5),
            "delayed_selective_error_rate": (
                None
                if self.delayed_selective_error_rate is None
                else round(self.delayed_selective_error_rate, 5)
            ),
            "delayed_labels_from_month": self.delayed_labels_from_month,
            "action": self.action,
            "reasons": self.reasons,
        }


class DelayedFeedbackDriftMonitor:
    """Monitors label-free confidence/grounding shift alongside delayed conformal risk decay.

    In clinical oncology, adjudicated survival/extraction feedback arrives `lag_months`
    after initial extraction. This monitor triggers `WIDEN_ABSTENTION` early on label-free
    shift signals and `RECALIBRATE` upon severe shift or confirmed delayed risk violation.
    """

    def __init__(
        self,
        abstainer: ConformalSelectiveAbstainer,
        lag_months: int = 4,
        ks_warn_threshold: float = 0.18,
        ks_recalibrate_threshold: float = 0.28,
        z_warn_threshold: float = 1.5,
        z_recalibrate_threshold: float = 2.5,
        grounding_delta_warn: float = 0.04,
        grounding_delta_recalibrate: float = 0.08,
        delayed_risk_margin: float = 0.02,
    ) -> None:
        self.abstainer = abstainer
        self.lag_months = lag_months
        self.ks_warn_threshold = ks_warn_threshold
        self.ks_recalibrate_threshold = ks_recalibrate_threshold
        self.z_warn_threshold = z_warn_threshold
        self.z_recalibrate_threshold = z_recalibrate_threshold
        self.grounding_delta_warn = grounding_delta_warn
        self.grounding_delta_recalibrate = grounding_delta_recalibrate
        self.delayed_risk_margin = delayed_risk_margin

        self._baseline_scores = abstainer.calibration_scores_
        self._baseline_mean = float(np.mean(self._baseline_scores)) if len(self._baseline_scores) else 0.1
        self._baseline_std = max(
            float(np.std(self._baseline_scores)) if len(self._baseline_scores) else 0.1,
            1e-4,
        )
        self._baseline_grounding_fail = 1.0 - abstainer.calibration_grounding_rate_
        # Buffer of (month, eval_tuples) awaiting delayed label arrival
        self._pending_batches: dict[int, list[tuple[str, OncologyExtraction, OncologyExtraction]]] = {}
        self.history: list[DriftWindowStatus] = []

    def observe_month(
        self,
        month: int,
        records: Sequence[ClinicalRecord],
        extractions: Sequence[OncologyExtraction],
        template_version: str = "v1",
    ) -> DriftWindowStatus:
        """Process one deployment month: compute online label-free shift + delayed label risk."""
        batch_scores: list[float] = []
        grounding_fails = 0
        abstained_count = 0
        eval_tuples: list[tuple[str, OncologyExtraction, OncologyExtraction]] = []

        for rec, ext in zip(records, extractions):
            res = self.abstainer.apply(rec.note_text, ext)
            for dec in res.decisions.values():
                batch_scores.append(dec.nonconformity_score)
                if not dec.grounded:
                    grounding_fails += 1
                if not dec.accepted:
                    abstained_count += 1
            if rec.ground_truth is not None:
                eval_tuples.append((rec.note_text, ext, rec.ground_truth))

        self._pending_batches[month] = eval_tuples
        scores_arr = np.asarray(batch_scores, dtype=float)
        n_fields = max(len(scores_arr), 1)
        mean_score = float(np.mean(scores_arr)) if len(scores_arr) else 0.0
        grounding_fail_rate = grounding_fails / n_fields
        abstention_rate = abstained_count / n_fields

        if len(self._baseline_scores) > 0 and len(scores_arr) > 0:
            ks_stat = float(stats.ks_2samp(self._baseline_scores, scores_arr).statistic)
        else:
            ks_stat = 0.0

        # Standard error of the batch mean vs calibration distribution
        se = self._baseline_std / math.sqrt(n_fields)
        z_shift = (mean_score - self._baseline_mean) / max(se, 1e-4)
        grounding_delta = grounding_fail_rate - self._baseline_grounding_fail

        # Delayed label arrival from (month - lag_months)
        delayed_month = month - self.lag_months
        delayed_risk: float | None = None
        delayed_from: int | None = None
        if delayed_month >= 0 and delayed_month in self._pending_batches:
            delayed_tuples = self._pending_batches[delayed_month]
            if delayed_tuples:
                metrics = self.abstainer.evaluate(delayed_tuples)
                delayed_risk = metrics.selective_error_rate
                delayed_from = delayed_month

        reasons: list[str] = []
        action: DriftAction = "OK"

        # Severe / confirmed drift -> RECALIBRATE
        if delayed_risk is not None and delayed_risk > self.abstainer.alpha + self.delayed_risk_margin:
            action = "RECALIBRATE"
            reasons.append(
                f"Delayed selective risk from month {delayed_from} ({delayed_risk:.3f}) "
                f"exceeded alpha+margin ({self.abstainer.alpha + self.delayed_risk_margin:.3f})"
            )
        if ks_stat >= self.ks_recalibrate_threshold and z_shift >= self.z_recalibrate_threshold:
            action = "RECALIBRATE"
            reasons.append(f"Severe label-free nonconformity shift (KS={ks_stat:.3f}, z={z_shift:.2f})")
        if grounding_delta >= self.grounding_delta_recalibrate:
            action = "RECALIBRATE"
            reasons.append(f"Grounding failure rate spiked by +{grounding_delta:.3f}")

        # Early label-free warning -> WIDEN_ABSTENTION
        if action == "OK":
            if ks_stat >= self.ks_warn_threshold or z_shift >= self.z_warn_threshold:
                action = "WIDEN_ABSTENTION"
                reasons.append(
                    f"Early label-free confidence/nonconformity shift (KS={ks_stat:.3f}, z={z_shift:.2f})"
                )
            if grounding_delta >= self.grounding_delta_warn:
                action = "WIDEN_ABSTENTION"
                reasons.append(f"Elevated grounding failure rate (+{grounding_delta:.3f})")

        status = DriftWindowStatus(
            month=month,
            n_records=len(records),
            template_version=template_version,
            online_mean_nonconformity=mean_score,
            ks_statistic=ks_stat,
            score_shift_z=z_shift,
            grounding_failure_rate=grounding_fail_rate,
            online_abstention_rate=abstention_rate,
            delayed_selective_error_rate=delayed_risk,
            delayed_labels_from_month=delayed_from,
            action=action,
            reasons=reasons,
        )
        self.history.append(status)
        return status

    def simulate_drift_scenario(
        self,
        extractor: BaseClinicalExtractor | None = None,
        n_months: int = 10,
        drift_start_month: int = 4,
        batch_size: int = 40,
        seed: int = 100,
    ) -> dict[str, Any]:
        """Run a deterministic multi-month deployment simulation with template drift and label lag."""
        pre_extractor = extractor or CalibratedMockExtractor(seed=seed)
        post_extractor = CalibratedMockExtractor(
            seed=seed,
            hallucination_rate=0.14,
            negation_flip_rate=0.38,
            historical_stage_error_rate=0.35,
            template_drift_penalty=0.30,
        )

        statuses: list[DriftWindowStatus] = []
        for month in range(n_months):
            is_drifted = month >= drift_start_month
            tmpl = "v2" if is_drifted else "v1"
            batch_records = generate_synthetic_oncology_cohort(
                n=batch_size,
                seed=seed + month * 17,
                template_version=tmpl,
            )
            active_ext = post_extractor if is_drifted else pre_extractor
            batch_extractions = active_ext.extract_batch(batch_records)
            status = self.observe_month(
                month=month,
                records=batch_records,
                extractions=batch_extractions,
                template_version=tmpl,
            )
            statuses.append(status)

        first_alert_month = next((s.month for s in statuses if s.action != "OK"), None)
        first_recalibrate_month = next((s.month for s in statuses if s.action == "RECALIBRATE"), None)
        return {
            "lag_months": self.lag_months,
            "drift_start_month": drift_start_month,
            "first_alert_month": first_alert_month,
            "first_recalibrate_month": first_recalibrate_month,
            "alerts_triggered": sum(1 for s in statuses if s.action != "OK"),
            "windows": [s.to_dict() for s in statuses],
        }
