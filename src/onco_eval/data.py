"""Clinical oncology extraction schema, synthetic benchmark generator, and public loaders."""

from __future__ import annotations

import csv
import json
import math
from pathlib import Path
from typing import Any, Literal

import numpy as np
from pydantic import BaseModel, Field, field_validator

BIOMARKER_NAMES: tuple[str, ...] = ("KRAS", "TP53", "BRCA1/2", "MSI_H")
BiomarkerStatus = Literal["POSITIVE", "NEGATIVE", "INDETERMINATE", "NOT_TESTED"]
TNMStage = Literal["I", "II", "III", "IV"]

EXTRACTION_FIELDS: tuple[str, ...] = (
    "primary_site",
    "histology",
    "tnm_stage",
    "ecog_ps",
    "biomarker:KRAS",
    "biomarker:TP53",
    "biomarker:BRCA1/2",
    "biomarker:MSI_H",
)

SITE_HISTOLOGY_MAP: dict[str, list[str]] = {
    "lung": ["adenocarcinoma", "squamous cell carcinoma"],
    "colorectal": ["adenocarcinoma", "mucinous adenocarcinoma"],
    "breast": ["invasive ductal carcinoma", "invasive lobular carcinoma"],
    "pancreatic": ["ductal adenocarcinoma"],
    "ovarian": ["high-grade serous carcinoma"],
    "endometrial": ["endometrioid adenocarcinoma"],
}

STAGE_TO_INT: dict[str, int] = {"I": 1, "II": 2, "III": 3, "IV": 4}
INT_TO_STAGE: dict[int, TNMStage] = {1: "I", 2: "II", 3: "III", 4: "IV"}


class OncologyExtraction(BaseModel):
    """Strict structured oncology extraction schema with provenance and uncertainty scores."""

    patient_id: str = Field(..., min_length=1)
    primary_site: str = Field(..., min_length=1)
    histology: str = Field(..., min_length=1)
    tnm_stage: TNMStage
    ecog_ps: int = Field(..., ge=0, le=4)
    biomarkers: dict[str, BiomarkerStatus]
    verbatim_evidence: dict[str, str] = Field(default_factory=dict)
    field_confidences: dict[str, float] = Field(default_factory=dict)
    field_logprobs: dict[str, float] = Field(default_factory=dict)
    refusal_triggered: bool = False
    refusal_reason: str | None = None

    @field_validator("primary_site", "histology")
    @classmethod
    def _normalize_text(cls, value: str) -> str:
        return value.strip().lower()

    @field_validator("biomarkers")
    @classmethod
    def _validate_biomarker_keys(
        cls, value: dict[str, BiomarkerStatus]
    ) -> dict[str, BiomarkerStatus]:
        expected = set(BIOMARKER_NAMES)
        provided = set(value.keys())
        missing = expected - provided
        extra = provided - expected
        if missing:
            raise ValueError(f"Missing required biomarker keys: {sorted(missing)}")
        if extra:
            raise ValueError(f"Unexpected biomarker keys: {sorted(extra)}")
        return value

    @field_validator("field_confidences")
    @classmethod
    def _validate_confidences(cls, value: dict[str, float]) -> dict[str, float]:
        for key, score in value.items():
            if not (0.0 <= score <= 1.0):
                raise ValueError(f"Confidence for '{key}' must be in [0, 1], got {score}")
        return value

    @field_validator("field_logprobs")
    @classmethod
    def _validate_logprobs(cls, value: dict[str, float]) -> dict[str, float]:
        for key, lp in value.items():
            if lp > 0.0:
                raise ValueError(f"Logprob for '{key}' must be <= 0.0, got {lp}")
        return value

    def to_flat_fields(self) -> dict[str, Any]:
        """Return all 8 canonical structured fields in a flat dictionary."""
        return {
            "primary_site": self.primary_site,
            "histology": self.histology,
            "tnm_stage": self.tnm_stage,
            "ecog_ps": self.ecog_ps,
            "biomarker:KRAS": self.biomarkers["KRAS"],
            "biomarker:TP53": self.biomarkers["TP53"],
            "biomarker:BRCA1/2": self.biomarkers["BRCA1/2"],
            "biomarker:MSI_H": self.biomarkers["MSI_H"],
        }

    def get_field_value(self, field: str) -> Any:
        """Retrieve a canonical field value by flat field name."""
        if field.startswith("biomarker:"):
            marker = field.split(":", 1)[1]
            return self.biomarkers[marker]
        return getattr(self, field)


class ClinicalRecord(BaseModel):
    """De-identified clinical oncology note paired with optional ground truth and survival outcome."""

    patient_id: str = Field(..., min_length=1)
    note_text: str = Field(..., min_length=1)
    ground_truth: OncologyExtraction | None = None
    age: float = Field(..., ge=18.0, le=100.0)
    sex: Literal["M", "F"]
    time_months: float = Field(..., gt=0.0)
    event_observed: int = Field(..., ge=0, le=1)
    metadata: dict[str, Any] = Field(default_factory=dict)


def _format_biomarker_sentence(
    marker: str,
    status: BiomarkerStatus,
    rng: np.random.Generator,
    template_version: str = "v1",
) -> tuple[str, bool, bool]:
    """Build a realistic clinical phrase for a biomarker; returns (phrase, is_negated, is_ambiguous)."""
    if template_version == "v2":
        if status == "POSITIVE":
            return f"NGS Panel ({marker}): PATHOGENIC VARIANT DETECTED [POS].", False, False
        if status == "NEGATIVE":
            return f"NGS Panel ({marker}): ruled out; wild-type / no alteration detected.", True, False
        if status == "INDETERMINATE":
            return f"NGS Panel ({marker}): equivocal VUS signal, indeterminate clinical significance.", False, True
        return f"NGS Panel ({marker}): assay deferred / not tested in this specimen.", False, False

    if status == "POSITIVE":
        if marker == "MSI_H":
            options = [
                "Mismatch repair IHC and PCR confirm MSI-H (microsatellite instability-high).",
                "Molecular profile positive for MSI-H phenotype.",
            ]
        else:
            options = [
                f"Targeted NGS detected a pathogenic {marker} mutation (positive).",
                f"Molecular profiling is positive for {marker} alteration.",
            ]
        return str(rng.choice(options)), False, False

    if status == "NEGATIVE":
        if marker == "MSI_H":
            options = [
                "Microsatellite stable (MSS); no MSI-H phenotype detected.",
                "Negative for MSI-H; mismatch repair proficient.",
            ]
        else:
            options = [
                f"No {marker} mutation detected on targeted sequencing panel.",
                f"{marker} wild-type; negative for pathogenic {marker} variant.",
                f"Testing ruled out {marker} mutation in tumor specimen.",
            ]
        return str(rng.choice(options)), True, False

    if status == "INDETERMINATE":
        options = [
            f"{marker} assay results are equivocal and currently indeterminate (VUS).",
            f"Borderline low-coverage signal for {marker}; status remains indeterminate.",
        ]
        return str(rng.choice(options)), False, True

    options = [
        f"{marker} biomarker testing was not tested due to insufficient tissue.",
        f"{marker} status: not tested at this time.",
    ]
    return str(rng.choice(options)), False, False


def generate_synthetic_oncology_cohort(
    n: int = 400,
    seed: int = 42,
    template_version: str = "v1",
) -> list[ClinicalRecord]:
    """Generate a deterministic, de-identified TCGA-style synthetic clinical oncology cohort.

    Includes controlled clinical edge cases:
    - Negated biomarkers ("no KRAS mutation detected", "MSI-H ruled out")
    - Historical vs. current staging ("Initially Stage I in 2021; current AJCC Stage IV")
    - Ambiguous/equivocal phrasing for indeterminate biomarkers and borderline ECOG
    - Paired survival outcomes (time_months, event_observed) correlated with stage, ECOG,
      biomarkers, and age under a Weibull proportional-hazards model with right-censoring.
    """
    rng = np.random.default_rng(seed)
    sites = list(SITE_HISTOLOGY_MAP.keys())
    site_probs = np.array([0.26, 0.22, 0.20, 0.12, 0.10, 0.10])
    stages: list[TNMStage] = ["I", "II", "III", "IV"]
    stage_probs = np.array([0.18, 0.24, 0.28, 0.30])
    records: list[ClinicalRecord] = []

    for idx in range(n):
        patient_id = f"TCGA-SYN-{seed:02d}-{idx + 1:04d}"
        primary_site = str(rng.choice(sites, p=site_probs))
        histology = str(rng.choice(SITE_HISTOLOGY_MAP[primary_site]))
        tnm_stage: TNMStage = str(rng.choice(stages, p=stage_probs))  # type: ignore[assignment]

        # ECOG correlates mildly with stage
        stage_num = STAGE_TO_INT[tnm_stage]
        ecog_probs_by_stage = {
            1: [0.55, 0.32, 0.10, 0.02, 0.01],
            2: [0.40, 0.35, 0.17, 0.06, 0.02],
            3: [0.22, 0.38, 0.25, 0.11, 0.04],
            4: [0.10, 0.28, 0.32, 0.20, 0.10],
        }
        ecog_ps = int(rng.choice([0, 1, 2, 3, 4], p=ecog_probs_by_stage[stage_num]))

        age = float(np.clip(rng.normal(63.0, 11.0), 28.0, 90.0))
        age = round(age, 1)
        if primary_site in ("ovarian", "endometrial"):
            sex: Literal["M", "F"] = "F"
        elif primary_site == "breast":
            sex = "F" if rng.random() < 0.98 else "M"
        else:
            sex = "M" if rng.random() < 0.52 else "F"

        # Site-conditioned biomarker probabilities [POSITIVE, NEGATIVE, INDETERMINATE, NOT_TESTED]
        biomarkers: dict[str, BiomarkerStatus] = {}
        bio_statuses: list[BiomarkerStatus] = [
            "POSITIVE",
            "NEGATIVE",
            "INDETERMINATE",
            "NOT_TESTED",
        ]
        marker_priors = {
            "KRAS": [0.42 if primary_site in ("colorectal", "pancreatic", "lung") else 0.15, 0.45, 0.07, 0.06],
            "TP53": [0.50, 0.35, 0.08, 0.07],
            "BRCA1/2": [0.28 if primary_site in ("breast", "ovarian") else 0.08, 0.62, 0.08, 0.22],
            "MSI_H": [0.18 if primary_site in ("colorectal", "endometrial") else 0.05, 0.72, 0.05, 0.18],
        }
        for marker in BIOMARKER_NAMES:
            probs = np.array(marker_priors[marker], dtype=float)
            probs = probs / probs.sum()
            biomarkers[marker] = str(rng.choice(bio_statuses, p=probs))  # type: ignore[assignment]

        # Build clinical note & verbatim evidence dictionary
        verbatim_evidence: dict[str, str] = {}
        has_historical_stage = False
        historical_stage: TNMStage | None = None
        has_negated_biomarker = False
        has_ambiguous_phrasing = False

        if template_version == "v2":
            dx_line = f"SYNOPTIC PATHOLOGY SUMMARY | Primary Organ: {primary_site} | Histologic Subtype: {histology}."
        else:
            dx_line = (
                f"PATHOLOGY & ONCOLOGY PROGRESS NOTE: {round(age)}-year-old "
                f"{'female' if sex == 'F' else 'male'} with biopsy-proven {primary_site} {histology}."
            )
        verbatim_evidence["primary_site"] = dx_line
        verbatim_evidence["histology"] = dx_line

        # Historical vs current staging edge case (~28% when stage >= II)
        if stage_num >= 2 and rng.random() < 0.28:
            has_historical_stage = True
            prior_num = int(rng.integers(1, stage_num))
            historical_stage = INT_TO_STAGE[prior_num]
            stage_line = (
                f"STAGING: Originally diagnosed with historical Stage {historical_stage} disease in 2021; "
                f"current restaging PET/CT confirms AJCC Stage {tnm_stage} disease."
            )
        else:
            if template_version == "v2":
                stage_line = f"TNM / AJCC RESTAGING: Current Stage {tnm_stage}."
            else:
                stage_line = f"STAGING: Current clinical AJCC TNM Stage {tnm_stage}."
        verbatim_evidence["tnm_stage"] = stage_line

        # ECOG sentence (with occasional ambiguous/hedged phrasing)
        if rng.random() < 0.18:
            has_ambiguous_phrasing = True
            ecog_line = (
                f"FUNCTIONAL STATUS: Patient appears somewhat fatigued; "
                f"documented ECOG performance status is {ecog_ps}."
            )
        else:
            ecog_line = f"FUNCTIONAL STATUS: ECOG performance status {ecog_ps}."
        verbatim_evidence["ecog_ps"] = ecog_line

        bio_lines: list[str] = []
        for marker in BIOMARKER_NAMES:
            phrase, is_neg, is_amb = _format_biomarker_sentence(
                marker, biomarkers[marker], rng, template_version=template_version
            )
            has_negated_biomarker = has_negated_biomarker or is_neg
            has_ambiguous_phrasing = has_ambiguous_phrasing or is_amb
            verbatim_evidence[f"biomarker:{marker}"] = phrase
            bio_lines.append(f"- {phrase}")

        note_text = "\n".join(
            [
                f"PATIENT_ID: {patient_id}",
                dx_line,
                stage_line,
                ecog_line,
                "MOLECULAR / BIOMARKER PANEL:",
                *bio_lines,
                "PLAN: Continue multidisciplinary tumor board review and routine surveillance.",
            ]
        )

        # Ground-truth confidence = 1.0, logprob = 0.0
        gt_conf = {f: 1.0 for f in EXTRACTION_FIELDS}
        gt_lp = {f: 0.0 for f in EXTRACTION_FIELDS}
        ground_truth = OncologyExtraction(
            patient_id=patient_id,
            primary_site=primary_site,
            histology=histology,
            tnm_stage=tnm_stage,
            ecog_ps=ecog_ps,
            biomarkers=biomarkers,
            verbatim_evidence=verbatim_evidence,
            field_confidences=gt_conf,
            field_logprobs=gt_lp,
        )

        # Paired survival outcome under Weibull Cox-PH model
        linear_predictor = (
            0.72 * (stage_num - 1)
            + 0.58 * ecog_ps
            + 0.48 * (1.0 if biomarkers["KRAS"] == "POSITIVE" else 0.0)
            + 0.36 * (1.0 if biomarkers["TP53"] == "POSITIVE" else 0.0)
            - 0.35 * (1.0 if biomarkers["BRCA1/2"] == "POSITIVE" else 0.0)
            - 0.50 * (1.0 if biomarkers["MSI_H"] == "POSITIVE" else 0.0)
            + 0.025 * (age - 63.0)
            + (0.40 if primary_site == "pancreatic" else 0.0)
            - (0.25 if primary_site == "breast" else 0.0)
        )
        # Weibull(shape=k, scale=lambda_i) where lambda_i = base_scale * exp(-eta / k)
        weibull_k = 1.6
        base_scale = 52.0
        scale_i = base_scale * math.exp(-linear_predictor / weibull_k)
        u = float(np.clip(rng.random(), 1e-6, 1.0 - 1e-6))
        event_time = scale_i * ((-math.log(u)) ** (1.0 / weibull_k))
        censor_time = float(rng.uniform(14.0, 60.0))

        observed_time = round(max(0.5, min(event_time, censor_time)), 2)
        event_observed = int(event_time <= censor_time)

        records.append(
            ClinicalRecord(
                patient_id=patient_id,
                note_text=note_text,
                ground_truth=ground_truth,
                age=age,
                sex=sex,
                time_months=observed_time,
                event_observed=event_observed,
                metadata={
                    "has_negated_biomarker": has_negated_biomarker,
                    "has_historical_stage": has_historical_stage,
                    "historical_stage": historical_stage,
                    "has_ambiguous_phrasing": has_ambiguous_phrasing,
                    "template_version": template_version,
                    "true_linear_predictor": round(linear_predictor, 4),
                },
            )
        )

    return records


def load_public_jsonl(path: str | Path) -> list[ClinicalRecord]:
    """Load public de-identified TCGA/MIMIC-derived oncology notes from a JSONL file.

    Each line must be a JSON object with at least `patient_id` and `note_text`.
    Optional fields: `age` (default 60.0), `sex` (default 'F'), `time_months` (default 12.0),
    `event_observed` (default 0), `ground_truth` (dict matching OncologyExtraction), `metadata`.
    """
    file_path = Path(path)
    records: list[ClinicalRecord] = []
    with file_path.open("r", encoding="utf-8") as fh:
        for line_num, raw_line in enumerate(fh, start=1):
            line = raw_line.strip()
            if not line:
                continue
            payload = json.loads(line)
            gt_payload = payload.get("ground_truth")
            gt = OncologyExtraction.model_validate(gt_payload) if gt_payload is not None else None
            record = ClinicalRecord(
                patient_id=str(payload["patient_id"]),
                note_text=str(payload["note_text"]),
                ground_truth=gt,
                age=float(payload.get("age", 60.0)),
                sex=payload.get("sex", "F"),
                time_months=float(payload.get("time_months", 12.0)),
                event_observed=int(payload.get("event_observed", 0)),
                metadata=dict(payload.get("metadata", {"source_line": line_num})),
            )
            records.append(record)
    return records


def load_public_csv(path: str | Path) -> list[ClinicalRecord]:
    """Load public de-identified TCGA/MIMIC-derived oncology notes from a CSV file.

    Required columns: `patient_id`, `note_text`.
    Optional ground-truth columns: `primary_site`, `histology`, `tnm_stage`, `ecog_ps`,
    `KRAS`, `TP53`, `BRCA1/2`, `MSI_H` (or JSON string in `biomarkers`).
    """
    file_path = Path(path)
    records: list[ClinicalRecord] = []
    with file_path.open("r", encoding="utf-8", newline="") as fh:
        reader = csv.DictReader(fh)
        for row_idx, row in enumerate(reader, start=1):
            gt: OncologyExtraction | None = None
            if row.get("primary_site") and row.get("tnm_stage"):
                if row.get("biomarkers"):
                    biomarkers = json.loads(row["biomarkers"])
                else:
                    biomarkers = {
                        m: row.get(m, "NOT_TESTED") or "NOT_TESTED" for m in BIOMARKER_NAMES
                    }
                gt = OncologyExtraction(
                    patient_id=str(row["patient_id"]),
                    primary_site=row["primary_site"],
                    histology=row.get("histology", "adenocarcinoma") or "adenocarcinoma",
                    tnm_stage=row["tnm_stage"],  # type: ignore[arg-type]
                    ecog_ps=int(row.get("ecog_ps", 1)),
                    biomarkers=biomarkers,
                )
            records.append(
                ClinicalRecord(
                    patient_id=str(row["patient_id"]),
                    note_text=str(row["note_text"]),
                    ground_truth=gt,
                    age=float(row.get("age", 60.0) or 60.0),
                    sex=(row.get("sex", "F") or "F"),  # type: ignore[arg-type]
                    time_months=float(row.get("time_months", 12.0) or 12.0),
                    event_observed=int(row.get("event_observed", 0) or 0),
                    metadata={"source_row": row_idx},
                )
            )
    return records
