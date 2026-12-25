"""onco-conformal-eval: Clinical Oncology NLP Evaluation & Conformal Risk Control Harness."""

from onco_eval.boundary import BoundaryAuditReport, BoundaryAuditSuite
from onco_eval.conformal import ConformalSelectiveAbstainer, DelayedFeedbackDriftMonitor
from onco_eval.data import (
    BIOMARKER_NAMES,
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
from onco_eval.survival import (
    TorchDeepSurvModel,
    XGBoostCoxModel,
    harrell_c_index,
    run_survival_benchmark,
)

__version__ = "0.1.0"

__all__ = [
    "BIOMARKER_NAMES",
    "EXTRACTION_FIELDS",
    "BaseClinicalExtractor",
    "BoundaryAuditReport",
    "BoundaryAuditSuite",
    "CalibratedMockExtractor",
    "ClinicalRecord",
    "ConformalSelectiveAbstainer",
    "DelayedFeedbackDriftMonitor",
    "OncologyExtraction",
    "OpenAICompatExtractor",
    "TorchDeepSurvModel",
    "XGBoostCoxModel",
    "__version__",
    "generate_synthetic_oncology_cohort",
    "harrell_c_index",
    "load_public_csv",
    "load_public_jsonl",
    "run_survival_benchmark",
]
