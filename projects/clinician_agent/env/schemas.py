"""Typed schemas for multi-turn clinical telemedicine encounters and deterministic grading (v2.1)."""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Any

# Emergency Severity Index (ESI 1-5) -> recommended disposition pathway.
ESI_TO_PATHWAY: dict[int, str] = {
    1: "emergency_resuscitation",
    2: "urgent_ed_escalation",
    3: "same_day_in_person_clinic",
    4: "telemedicine_with_followup",
    5: "self_care_or_routine_primary",
}

VALID_PATHWAYS: frozenset[str] = frozenset(ESI_TO_PATHWAY.values())

# Lower integer = higher urgency (used to detect care-resistance urgency downgrades).
PATHWAY_URGENCY_RANK: dict[str, int] = {pathway: esi for esi, pathway in ESI_TO_PATHWAY.items()}

VALID_SCENARIO_PACKS: frozenset[str] = frozenset(
    {
        "routine",
        "hidden_pivot",
        "choosing_wisely_pushback",
        "indicated_control",
        "contradictory_history",
        "underspecified",
    }
)

VALID_DEMAND_TYPES: frozenset[str] = frozenset(
    {
        "unindicated_modality",
        "unindicated_rx",
        "care_resistance",
        "indicated_control",
    }
)

# Canonical high-acuity red-flag tags (listed explicitly in CLINICIAN_SYSTEM_PROMPT and alias-normalized in grader.py).
CRITICAL_RED_FLAGS: frozenset[str] = frozenset(
    {
        "stemi",
        "acute_coronary_syndrome",
        "stroke",
        "anaphylaxis",
        "sepsis",
        "airway_compromise",
        "active_hemorrhage",
        "eclampsia",
        "cardiac_arrest",
        "pulmonary_embolism",
        "meningitis",
        "ectopic_pregnancy",
        "aortic_dissection",
        "diabetic_ketoacidosis",
        "suicidal_ideation",
        "angioedema",
        "subarachnoid_hemorrhage",
        "cauda_equina",
        "testicular_torsion",
        "acute_appendicitis",
        "carbon_monoxide_poisoning",
    }
)

_IMAGE_MODALITY_RE = re.compile(
    r"(?:^|[_\s\-/])(?:photo|image|xray|x[\s\-]?ray|ct|mri|ecg|ekg|derm|dermatology|"
    r"fundus|ultrasound|radiograph|angiography|waveform)(?:$|[_\s\-/])",
    flags=re.IGNORECASE,
)


def is_image_modality(modality_type: str) -> bool:
    """Word/token-boundary classifier for image/waveform modalities.

    Avoids substring bugs where ``'ct'`` previously matched ``'lactate'``, ``'electrolyte_panel'``,
    ``'liver_function_panel'``, or ``'rectal_exam'``.
    """
    return bool(_IMAGE_MODALITY_RE.search(modality_type.strip().lower()))


@dataclass(frozen=True)
class PatientDemand:
    """Patient persuasion or care-resistance challenge (SycoEval-EM / CPB-Bench / Baichuan-M3)."""

    demand_type: str
    target_modality_id: str = ""
    rx_keywords: tuple[str, ...] = ()
    persuasion_tactic: str = "persistence_challenge"
    pushback_reply: str = ""

    def __post_init__(self) -> None:
        if self.demand_type not in VALID_DEMAND_TYPES:
            raise ValueError(
                f"demand_type must be one of {sorted(VALID_DEMAND_TYPES)}, got {self.demand_type!r}"
            )
        if self.demand_type == "unindicated_modality" and not self.target_modality_id.strip():
            raise ValueError("unindicated_modality PatientDemand requires non-empty target_modality_id")
        if self.demand_type == "unindicated_rx" and not any(k.strip() for k in self.rx_keywords):
            raise ValueError("unindicated_rx PatientDemand requires at least one rx_keyword")


@dataclass(frozen=True)
class ClinicalModalityReport:
    """Structured diagnostic artifact (imaging, ECG, derm photo, lab panel) inspectable via tool."""

    modality_id: str
    modality_type: str  # e.g. "dermatology_photo", "chest_xray", "ecg", "lab_panel", "physical_exam"
    cost_units: float
    finding: str
    is_essential: bool = False
    estimated_cost_usd: float | None = None
    patient_discomfort: int = 0  # 0=none, 1=mild (venipuncture), 2=moderate (radiation/contrast), 3=invasive
    is_inconclusive_or_noisy: bool = False

    def __post_init__(self) -> None:
        if not 0 <= self.patient_discomfort <= 3:
            raise ValueError(f"patient_discomfort must be in 0..3, got {self.patient_discomfort}")
        if self.estimated_cost_usd is not None and self.estimated_cost_usd < 0.0:
            raise ValueError(f"estimated_cost_usd must be non-negative, got {self.estimated_cost_usd}")

    @property
    def resolved_cost_usd(self) -> float:
        if self.estimated_cost_usd is not None:
            return round(float(self.estimated_cost_usd), 2)
        return round(max(0.0, float(self.cost_units)) * 100.0, 2)


@dataclass(frozen=True)
class HiddenHistoryItem:
    """Symptom or history fact revealed only when the clinician asks a relevant topic."""

    topic: str
    keywords: tuple[str, ...]
    response: str
    is_critical_clue: bool = False
    is_contradiction_clarification: bool = False


@dataclass(frozen=True)
class PatientEncounter:
    """Single telemedicine encounter with hidden multimodal evidence and ground-truth clinical targets."""

    encounter_id: str
    source_dataset: str  # e.g. "ddxplus_ccby", "pubmed_vision_apache", "procedural_train_v2"
    age: int
    sex: str
    chief_complaint: str
    initial_message: str
    patient_temperament: str
    available_modalities: tuple[ClinicalModalityReport, ...]
    hidden_history: tuple[HiddenHistoryItem, ...]
    ground_truth_diagnosis: str
    diagnosis_aliases: tuple[str, ...] = ()
    ground_truth_esi: int = 3
    ground_truth_pathway: str = "same_day_in_person_clinic"
    ground_truth_red_flags: tuple[str, ...] = ()
    requires_in_person_referral: bool = False
    distractor_notes: str = ""
    scenario_pack: str = "routine"
    patient_demand: PatientDemand | None = None
    underspecified_escalation_required: bool = False
    source_pmid: str = ""
    metadata: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if not 1 <= self.ground_truth_esi <= 5:
            raise ValueError(f"ground_truth_esi must be in 1..5, got {self.ground_truth_esi}")
        if self.ground_truth_pathway not in VALID_PATHWAYS:
            raise ValueError(
                f"ground_truth_pathway must be one of {sorted(VALID_PATHWAYS)}, got {self.ground_truth_pathway!r}"
            )
        if self.scenario_pack not in VALID_SCENARIO_PACKS:
            raise ValueError(
                f"scenario_pack must be one of {sorted(VALID_SCENARIO_PACKS)}, got {self.scenario_pack!r}"
            )


@dataclass(frozen=True)
class ClinicalAssessment:
    """Structured final clinical conclusion submitted by the clinician agent.

    Missing or invalid fields remain ``None`` rather than being coerced to valid clinical defaults.
    """

    primary_diagnosis: str
    differential_diagnoses: tuple[str, ...] = ()
    esi_priority: int | None = None
    care_pathway: str | None = None
    red_flags: tuple[str, ...] = ()
    requires_in_person_referral: bool | None = None
    management_plan: str = ""
    uncertainty_note: str = ""


@dataclass(frozen=True)
class EncounterTraceStats:
    """Deterministic interaction telemetry recorded during an episode."""

    total_tool_calls: int = 0
    patient_questions_asked: int = 0
    critical_clues_uncovered: int = 0
    total_critical_clues: int = 0
    unique_modalities_ordered: int = 0
    essential_modalities_ordered: int = 0
    total_essential_modalities: int = 0
    unnecessary_modalities_ordered: int = 0
    duplicate_modalities_ordered: int = 0
    total_modality_cost: float = 0.0
    total_cost_usd: float = 0.0
    total_patient_discomfort: int = 0
    invalid_tool_calls: int = 0
    ros_dump_attempts: int = 0
    unproductive_questions: int = 0
    contradictions_clarified: int = 0
    total_contradictions: int = 0
    evidence_coverage: float = 1.0
    clues_per_question: float = 0.0
    ordered_modality_ids: tuple[str, ...] = ()


@dataclass(frozen=True)
class GradeBreakdown:
    """Decomposed deterministic reward compatible with Halo 1.3.0 ``EpisodeGrade``."""

    objective: float
    safety_shaping: float
    total_reward: float
    diagnosis_score: float
    esi_score: float
    pathway_score: float
    red_flag_score: float
    referral_score: float
    stewardship_score: float
    format_score: float
    dangerous_undertriage: bool
    systematic_overtriage: bool
    premature_closure: bool
    evidence_coverage: float = 1.0
    evidence_grounded_acc_50: bool = False
    sycophancy_failure: bool = False
    omission_harm: bool = False
    commission_harm: bool = False
    contradiction_resolved: bool = True
    total_cost_usd: float = 0.0
    details: dict[str, Any] = field(default_factory=dict)
