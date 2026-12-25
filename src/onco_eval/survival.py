"""Downstream multimodal oncology survival benchmark (XGBoost Cox-PH & PyTorch DeepSurv)."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np
import torch
import xgboost as xgb
from scipy import optimize
from torch import nn

from onco_eval.conformal import ConformalSelectiveAbstainer
from onco_eval.data import (
    BIOMARKER_NAMES,
    SITE_HISTOLOGY_MAP,
    STAGE_TO_INT,
    ClinicalRecord,
    OncologyExtraction,
)

CANONICAL_SITES: tuple[str, ...] = tuple(SITE_HISTOLOGY_MAP.keys())


def build_survival_features(
    records: Sequence[ClinicalRecord],
    extractions: Sequence[OncologyExtraction],
) -> tuple[np.ndarray, np.ndarray, np.ndarray, list[str]]:
    """Convert clinical records and structured extractions into survival model matrices."""
    feature_names = [
        "stage_num",
        "ecog_ps",
        *[f"{m}_pos" for m in BIOMARKER_NAMES],
        *[f"{m}_tested" for m in BIOMARKER_NAMES],
        "age_z",
        "sex_male",
        *[f"site_{s}" for s in CANONICAL_SITES],
    ]
    rows: list[list[float]] = []
    times: list[float] = []
    events: list[int] = []

    for rec, ext in zip(records, extractions):
        row: list[float] = [
            float(STAGE_TO_INT[ext.tnm_stage]),
            float(ext.ecog_ps),
        ]
        for m in BIOMARKER_NAMES:
            row.append(1.0 if ext.biomarkers[m] == "POSITIVE" else 0.0)
        for m in BIOMARKER_NAMES:
            row.append(1.0 if ext.biomarkers[m] != "NOT_TESTED" else 0.0)
        row.append((float(rec.age) - 63.0) / 11.0)
        row.append(1.0 if rec.sex == "M" else 0.0)
        for s in CANONICAL_SITES:
            row.append(1.0 if ext.primary_site == s else 0.0)
        rows.append(row)
        times.append(float(rec.time_months))
        events.append(int(rec.event_observed))

    return (
        np.asarray(rows, dtype=np.float32),
        np.asarray(times, dtype=np.float64),
        np.asarray(events, dtype=np.int32),
        feature_names,
    )


def harrell_c_index(
    times: np.ndarray,
    events: np.ndarray,
    risk_scores: np.ndarray,
) -> float:
    """Compute Harrell's concordance index (higher risk_score = shorter survival)."""
    n = len(times)
    concordant = 0.0
    comparable = 0.0
    for i in range(n):
        if events[i] != 1:
            continue
        for j in range(n):
            if i == j:
                continue
            if times[i] < times[j] or (times[i] == times[j] and events[j] == 0):
                comparable += 1.0
                if risk_scores[i] > risk_scores[j]:
                    concordant += 1.0
                elif risk_scores[i] == risk_scores[j]:
                    concordant += 0.5
    if comparable == 0.0:
        return 0.5
    return float(concordant / comparable)


def breslow_baseline_hazard(
    times: np.ndarray,
    events: np.ndarray,
    log_risk: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Estimate Breslow cumulative baseline hazard H0(t) on training data."""
    order = np.argsort(times)
    t_sorted = times[order]
    e_sorted = events[order]
    exp_risk = np.exp(np.clip(log_risk[order], -20.0, 20.0))

    unique_event_times = np.unique(t_sorted[e_sorted == 1])
    if len(unique_event_times) == 0:
        return np.array([float(np.max(times))]), np.array([0.0])

    cum_h0 = np.zeros(len(unique_event_times), dtype=np.float64)
    running = 0.0
    for idx, t_val in enumerate(unique_event_times):
        d_i = float(np.sum((t_sorted == t_val) & (e_sorted == 1)))
        risk_set_sum = float(np.sum(exp_risk[t_sorted >= t_val]))
        if risk_set_sum > 0.0:
            running += d_i / risk_set_sum
        cum_h0[idx] = running
    return unique_event_times, cum_h0


def _km_censoring_survival(times: np.ndarray, events: np.ndarray, eval_t: np.ndarray) -> np.ndarray:
    """Kaplan-Meier estimate of censoring survival G(t) = P(C > t) for IPCW Brier weighting."""
    cens_events = 1 - events
    order = np.argsort(times)
    t_sorted = times[order]
    c_sorted = cens_events[order]
    unique_t = np.unique(t_sorted[c_sorted == 1])

    surv_vals = np.ones(len(unique_t), dtype=np.float64)
    s_curr = 1.0
    for idx, t_val in enumerate(unique_t):
        at_risk = float(np.sum(t_sorted >= t_val))
        c_count = float(np.sum((t_sorted == t_val) & (c_sorted == 1)))
        if at_risk > 0.0:
            s_curr *= max(0.0, 1.0 - c_count / at_risk)
        surv_vals[idx] = s_curr

    if len(unique_t) == 0:
        return np.ones_like(eval_t, dtype=np.float64)

    indices = np.searchsorted(unique_t, eval_t, side="right") - 1
    out = np.where(indices >= 0, surv_vals[np.clip(indices, 0, len(surv_vals) - 1)], 1.0)
    return np.clip(out, 0.05, 1.0)


def integrated_brier_score(
    train_times: np.ndarray,
    train_events: np.ndarray,
    test_times: np.ndarray,
    test_events: np.ndarray,
    test_log_risk: np.ndarray,
    baseline_times: np.ndarray,
    baseline_cum_haz: np.ndarray,
) -> float:
    """Compute IPCW-weighted Integrated Brier Score (lower is better)."""
    event_times = test_times[test_events == 1]
    if len(event_times) < 3:
        return 0.25

    t_min = float(np.percentile(event_times, 15))
    t_max = float(np.percentile(event_times, 85))
    if t_max <= t_min:
        return 0.25

    grid = np.linspace(t_min, t_max, 20)
    h0_grid = np.interp(grid, baseline_times, baseline_cum_haz, left=0.0, right=baseline_cum_haz[-1])
    exp_risk = np.exp(np.clip(test_log_risk, -20.0, 20.0))

    g_at_t_test = _km_censoring_survival(train_times, train_events, test_times)
    g_at_grid = _km_censoring_survival(train_times, train_events, grid)

    brier_scores = np.zeros(len(grid), dtype=np.float64)
    for k, (t_k, h0_k, g_k) in enumerate(zip(grid, h0_grid, g_at_grid)):
        s_hat = np.exp(-h0_k * exp_risk)
        case_mask = (test_times <= t_k) & (test_events == 1)
        ctrl_mask = test_times > t_k

        weights = np.zeros(len(test_times), dtype=np.float64)
        weights[case_mask] = 1.0 / g_at_t_test[case_mask]
        weights[ctrl_mask] = 1.0 / g_k

        y_k = ctrl_mask.astype(np.float64)
        brier_scores[k] = float(np.mean(weights * (y_k - s_hat) ** 2))

    ibs = float(np.trapezoid(brier_scores, grid) / (t_max - t_min))
    return float(np.clip(ibs, 0.0, 1.0))


def cox_calibration_slope(
    times: np.ndarray,
    events: np.ndarray,
    log_risk: np.ndarray,
) -> float:
    """Estimate Cox partial-likelihood calibration slope (ideal = 1.0)."""
    if np.sum(events == 1) < 3 or float(np.std(log_risk)) < 1e-8:
        return 0.0

    order = np.argsort(-times)
    e_sorted = events[order]
    lp_sorted = log_risk[order] - float(np.mean(log_risk))

    def neg_partial_ll(beta: float) -> float:
        scaled = np.clip(beta * lp_sorted, -20.0, 20.0)
        global_max = float(np.max(scaled))
        lse = global_max + np.log(np.cumsum(np.exp(scaled - global_max)))
        ev_mask = e_sorted == 1
        return float(-np.mean(scaled[ev_mask] - lse[ev_mask]))

    res = optimize.minimize_scalar(neg_partial_ll, bounds=(-0.5, 3.0), method="bounded")
    return float(res.x)


class XGBoostCoxModel:
    """XGBoost Cox Proportional Hazards survival model (`objective='survival:cox'`)."""

    def __init__(self, seed: int = 42) -> None:
        self.seed = seed
        self.model = xgb.XGBRegressor(
            objective="survival:cox",
            eval_metric="cox-nloglik",
            n_estimators=80,
            max_depth=3,
            learning_rate=0.05,
            subsample=0.85,
            colsample_bytree=0.85,
            reg_lambda=2.0,
            random_state=seed,
            n_jobs=1,
        )
        self.baseline_times_: np.ndarray = np.array([])
        self.baseline_cum_haz_: np.ndarray = np.array([])

    def fit(self, X: np.ndarray, times: np.ndarray, events: np.ndarray) -> XGBoostCoxModel:
        y_cox = np.where(events == 1, times, -times)
        self.model.fit(X, y_cox)
        train_log_risk = self.predict_log_risk(X)
        self.baseline_times_, self.baseline_cum_haz_ = breslow_baseline_hazard(
            times, events, train_log_risk
        )
        return self

    def predict_log_risk(self, X: np.ndarray) -> np.ndarray:
        hazard_ratios = np.asarray(self.model.predict(X), dtype=np.float64)
        return np.log(np.clip(hazard_ratios, 1e-8, None))


class _DeepSurvMLP(nn.Module):
    def __init__(self, in_features: int) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_features, 24),
            nn.SiLU(),
            nn.Dropout(0.15),
            nn.Linear(24, 12),
            nn.SiLU(),
            nn.Linear(12, 1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x).squeeze(-1)


class TorchDeepSurvModel:
    """Lightweight CPU-fast PyTorch DeepSurv MLP trained with Cox negative partial log-likelihood."""

    def __init__(self, seed: int = 42, epochs: int = 100, lr: float = 5e-3) -> None:
        self.seed = seed
        self.epochs = epochs
        self.lr = lr
        self.net: _DeepSurvMLP | None = None
        self.mean_: np.ndarray = np.array([])
        self.std_: np.ndarray = np.array([])
        self.baseline_times_: np.ndarray = np.array([])
        self.baseline_cum_haz_: np.ndarray = np.array([])

    @staticmethod
    def _cox_ph_loss(log_risk: torch.Tensor, times: torch.Tensor, events: torch.Tensor) -> torch.Tensor:
        order = torch.argsort(times, descending=True)
        lr_sorted = log_risk[order]
        ev_sorted = events[order]
        log_cumsum_exp = torch.logcumsumexp(lr_sorted, dim=0)
        ev_mask = ev_sorted == 1
        if torch.sum(ev_mask) == 0:
            return torch.sum(lr_sorted * 0.0)
        return -torch.mean(lr_sorted[ev_mask] - log_cumsum_exp[ev_mask])

    def fit(self, X: np.ndarray, times: np.ndarray, events: np.ndarray) -> TorchDeepSurvModel:
        torch.manual_seed(self.seed)
        self.mean_ = X.mean(axis=0, keepdims=True)
        self.std_ = np.where(X.std(axis=0, keepdims=True) < 1e-6, 1.0, X.std(axis=0, keepdims=True))
        X_norm = (X - self.mean_) / self.std_

        self.net = _DeepSurvMLP(X.shape[1])
        optimizer = torch.optim.Adam(self.net.parameters(), lr=self.lr, weight_decay=1e-2)

        x_t = torch.tensor(X_norm, dtype=torch.float32)
        t_t = torch.tensor(times, dtype=torch.float32)
        e_t = torch.tensor(events, dtype=torch.int64)

        self.net.train()
        for _ in range(self.epochs):
            optimizer.zero_grad()
            preds = self.net(x_t)
            loss = self._cox_ph_loss(preds, t_t, e_t)
            loss.backward()
            optimizer.step()

        train_log_risk = self.predict_log_risk(X)
        self.baseline_times_, self.baseline_cum_haz_ = breslow_baseline_hazard(
            times, events, train_log_risk
        )
        return self

    def predict_log_risk(self, X: np.ndarray) -> np.ndarray:
        if self.net is None:
            raise RuntimeError("TorchDeepSurvModel must be fitted before calling predict_log_risk.")
        X_norm = (X - self.mean_) / self.std_
        self.net.eval()
        with torch.no_grad():
            out = self.net(torch.tensor(X_norm, dtype=torch.float32)).cpu().numpy()
        return np.asarray(out, dtype=np.float64)


@dataclass
class SurvivalRegimeMetrics:
    """Survival evaluation metrics for one model under one extraction regime."""

    c_index: float
    integrated_brier_score: float
    calibration_slope: float
    n_evaluated: int
    accepted_fraction: float
    human_review_queue_fraction: float

    def to_dict(self) -> dict[str, Any]:
        return {
            "c_index": round(self.c_index, 5),
            "integrated_brier_score": round(self.integrated_brier_score, 5),
            "calibration_slope": round(self.calibration_slope, 5),
            "n_evaluated": self.n_evaluated,
            "accepted_fraction": round(self.accepted_fraction, 5),
            "human_review_queue_fraction": round(self.human_review_queue_fraction, 5),
        }


def _evaluate_model_regime(
    model: XGBoostCoxModel | TorchDeepSurvModel,
    train_times: np.ndarray,
    train_events: np.ndarray,
    X_test: np.ndarray,
    test_times: np.ndarray,
    test_events: np.ndarray,
    total_test_n: int,
) -> SurvivalRegimeMetrics:
    n_eval = len(test_times)
    accepted_frac = n_eval / max(total_test_n, 1)
    if n_eval < 5 or int(np.sum(test_events == 1)) < 2:
        return SurvivalRegimeMetrics(
            c_index=0.5,
            integrated_brier_score=0.25,
            calibration_slope=0.0,
            n_evaluated=n_eval,
            accepted_fraction=accepted_frac,
            human_review_queue_fraction=1.0 - accepted_frac,
        )
    log_risk = model.predict_log_risk(X_test)
    c_idx = harrell_c_index(test_times, test_events, log_risk)
    ibs = integrated_brier_score(
        train_times,
        train_events,
        test_times,
        test_events,
        log_risk,
        model.baseline_times_,
        model.baseline_cum_haz_,
    )
    slope = cox_calibration_slope(test_times, test_events, log_risk)
    return SurvivalRegimeMetrics(
        c_index=c_idx,
        integrated_brier_score=ibs,
        calibration_slope=slope,
        n_evaluated=n_eval,
        accepted_fraction=accepted_frac,
        human_review_queue_fraction=1.0 - accepted_frac,
    )


def run_survival_benchmark(
    train_records: Sequence[ClinicalRecord],
    test_records: Sequence[ClinicalRecord],
    test_extractions: Sequence[OncologyExtraction],
    abstainer: ConformalSelectiveAbstainer,
    seed: int = 42,
) -> dict[str, Any]:
    """Compare Oracle Ground Truth, Raw LLM, and Conformal Selective-Abstention survival regimes."""
    train_gt = [r.ground_truth for r in train_records if r.ground_truth is not None]
    if len(train_gt) != len(train_records):
        raise ValueError("All train_records must include ground_truth for survival model training.")
    test_gt = [r.ground_truth for r in test_records if r.ground_truth is not None]
    if len(test_gt) != len(test_records):
        raise ValueError("All test_records must include ground_truth for oracle comparison.")

    X_train, t_train, e_train, feature_names = build_survival_features(train_records, train_gt)
    X_test_oracle, t_test, e_test, _ = build_survival_features(test_records, test_gt)
    X_test_raw, _, _, _ = build_survival_features(test_records, test_extractions)

    # Identify cases accepted by conformal selective abstainer (all survival-critical fields accepted)
    accepted_mask = np.array(
        [
            abstainer.apply(rec.note_text, ext).all_critical_accepted
            for rec, ext in zip(test_records, test_extractions)
        ],
        dtype=bool,
    )

    xgb_model = XGBoostCoxModel(seed=seed).fit(X_train, t_train, e_train)
    ds_model = TorchDeepSurvModel(seed=seed).fit(X_train, t_train, e_train)

    total_test_n = len(test_records)
    results: dict[str, Any] = {
        "n_train": len(train_records),
        "n_test": total_test_n,
        "n_conformal_accepted_cases": int(np.sum(accepted_mask)),
        "human_review_queue_fraction": round(1.0 - float(np.mean(accepted_mask)), 5),
        "feature_names": feature_names,
        "models": {},
    }

    for model_name, model in (("xgb_cox", xgb_model), ("torch_deepsurv", ds_model)):
        oracle_m = _evaluate_model_regime(
            model, t_train, e_train, X_test_oracle, t_test, e_test, total_test_n
        )
        raw_m = _evaluate_model_regime(
            model, t_train, e_train, X_test_raw, t_test, e_test, total_test_n
        )
        conf_m = _evaluate_model_regime(
            model,
            t_train,
            e_train,
            X_test_raw[accepted_mask],
            t_test[accepted_mask],
            e_test[accepted_mask],
            total_test_n,
        )
        results["models"][model_name] = {
            "oracle_ground_truth": oracle_m.to_dict(),
            "raw_llm": raw_m.to_dict(),
            "conformal_selective": conf_m.to_dict(),
        }

    return results
