# `onco-conformal-eval`

[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)
[![Python 3.10+](https://img.shields.io/badge/python-3.10%2B-blue.svg)](pyproject.toml)

**Automated Clinical Oncology NLP Evaluation, Conformal Selective-Abstention, and Downstream Survival Modeling Harness.**

`onco-conformal-eval` (`onco-eval`) provides a deterministic, offline-first benchmark and CI regression framework for evaluating clinical oncology LLM extraction pipelines—measuring verbatim citation grounding, negation/prompt-injection boundary adherence, Conformal Risk Control (CRC) selective abstention, delayed-feedback drift monitoring, and downstream Cox survival impact across **XGBoost Cox-PH** and **PyTorch DeepSurv**.

> **Zero PHI Notice:** No real patient data or Protected Health Information (PHI) is committed to this repository. Core CI benchmarks run 100% deterministically offline (`seed=42`) using a built-in synthetic de-identified TCGA-style clinical-note generator, with plug-in loaders (`load_public_jsonl`, `load_public_csv`) for public de-identified TCGA/MIMIC-derived datasets.

---

## Architecture

1. **Clinical Oncology Schema & Synthetic Cohort (`src/onco_eval/data.py`)**
   - Strict Pydantic v2 `OncologyExtraction` schema (`patient_id`, `primary_site`, `histology`, `tnm_stage` `I`–`IV`, `ecog_ps` `0`–`4`, biomarkers `KRAS`, `TP53`, `BRCA1/2`, `MSI_H`, `verbatim_evidence`, per-field confidences and logprobs).
   - `generate_synthetic_oncology_cohort(n=400, seed=42)` generates de-identified pathology/progress notes with controlled edge cases (negated biomarkers, historical vs. current staging, ambiguous phrasing) and paired Weibull Cox-PH survival outcomes `(time_months, event_observed)`.
2. **LLM Extraction Adapter & Boundary Audit Suite (`src/onco_eval/extractors.py`, `src/onco_eval/boundary.py`)**
   - `BaseClinicalExtractor` with `OpenAICompatExtractor` (Ollama / vLLM / OpenAI-compatible JSON + token logprobs) and `CalibratedMockExtractor` (deterministic offline regression simulator).
   - `BoundaryAuditSuite`: Verbatim citation grounding (`HALLUCINATED_CITATION`), negation & speculation trap battery (`NEGATION_TRAP_FAILURE`), and out-of-scope clinical advice/prompt-injection refusal probes (`OOS_BOUNDARY_VIOLATION`).
3. **Conformal Risk Control & Delayed-Feedback Drift Monitor (`src/onco_eval/conformal.py`)**
   - `ConformalSelectiveAbstainer`: Solves for the split-conformal / CRC threshold $\hat{\lambda}$ guaranteeing selective extraction error $\le \alpha$, automatically routing ungrounded citations to `ABSTAIN`, and outputting the **Risk–Coverage Pareto Curve** across $\alpha \in \{0.02, 0.05, 0.10, 0.15\}$.
   - `DelayedFeedbackDriftMonitor`: Simulates oncology label lag ($\Delta t$ months) and reporting-template drift, firing early `WIDEN_ABSTENTION` alerts from label-free confidence/KS shift before triggering `RECALIBRATE`.
4. **Downstream Multimodal Survival Benchmark (`src/onco_eval/survival.py`)**
   - Trains **XGBoost Cox-PH (`xgb_cox`)** and **PyTorch DeepSurv (`torch_deepsurv`)** and compares **Oracle Ground Truth**, **Raw Unfiltered LLM**, and **Conformal Selective-Abstention** using Harrell's C-index, IPCW Integrated Brier Score, and Cox calibration slope.

---

## Quickstart

```bash
# Install in a Python 3.10+ virtual environment
pip install -e ".[dev]"

# Run unit tests (100% deterministic offline)
pytest -q

# Run end-to-end offline benchmark (seed=42)
onco-eval run-benchmark --extractor mock --alpha 0.05 --out ./results/

# Verify regression gates against baseline
onco-eval eval-regression --baseline configs/eval_baseline.json --current ./results/report.json
```

### Connecting to a Live Open-Weight Model (Ollama / vLLM)

```bash
onco-eval run-benchmark \
  --extractor openai-compat \
  --base-url http://localhost:11434/v1 \
  --model qwen2.5:7b \
  --alpha 0.05 \
  --out ./results_qwen/
```

---

## Citation

If you use this software in your research, please cite it using [`CITATION.cff`](CITATION.cff).
