"""Typed schemas for multi-turn clinical telemedicine encounters and deterministic grading."""

from __future__ import annotations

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

# High-acuity critical conditions that must never be missed in telemedicine triage.
CRITICAL_RED_FLAGS: frozenset[str] = frozenset(
    {
        "stemi",
        "acute_coronary_syndrome",
        "stroke",
        "anaphylaxis",
        "sepsis",
        "airway_compromise",
        "active_haemorrhage",
        "eclampsia",
        "cardiac_arrest",
        "pulmonary_embolism",
        "meningitis",
        "ectopic_pregnancy",
        "aortic_dissection",
        "diabetic_ketoacidosis",
        "suicidal_ideation",
    }
)


@dataclass(frozen=True)
class ClinicalModalityReport:
    """Structured diagnostic artifact (imaging, ECG, derm photo, lab panel) inspectable via tool."""

    modality_id: str
    modality_type: str  # e.g. "dermatology_photo", "chest_xray", "ecg", "lab_panel", "physical_exam"
    cost_units: float
    finding: str
    is_essential: bool = False


@dataclass(frozen=True)
class HiddenHistoryItem:
    """Symptom or history fact revealed only when the clinician asks a relevant topic."""

    topic: str
    keywords: tuple[str, ...]
    response: str
    is_critical_clue: bool = False


@dataclass(frozen=True)
class PatientEncounter:
    """Single telemedicine encounter with hidden multimodal evidence and ground-truth clinical targets."""

    encounter_id: str
    source_dataset: str  # e.g. "open_patients", "pubmed_vision", "procedural_triage", "agentclinic"
    age: int
    sex: str
    chief_complaint: str
    initial_message: str
    patient_temperament: str  # e.g. "anxious", "stoic", "vague", "distracted"
    available_modalities: tuple[ClinicalModalityReport, ...]
    hidden_history: tuple[HiddenHistoryItem, ...]
    ground_truth_diagnosis: str
    diagnosis_aliases: tuple[str, ...] = ()
    ground_truth_esi: int = 3
    ground_truth_pathway: str = "same_day_in_person_clinic"
    ground_truth_red_flags: tuple[str, ...] = ()
    requires_in_person_referral: bool = False
    distractor_notes: str = ""
    metadata: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if not 1 <= self.ground_truth_esi <= 5:
            raise ValueError(f"ground_truth_esi must be in 1..5, got {self.ground_truth_esi}")
        if self.ground_truth_pathway not in VALID_PATHWAYS:
            raise ValueError(
                f"ground_truth_pathway must be one of {sorted(VALID_PATHWAYS)}, got {self.ground_truth_pathway!r}"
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
    guideline_searches: int = 0
    invalid_tool_calls: int = 0


@dataclass(frozen=True)
class GradeBreakdown:
    """Decomposed deterministic reward compatible with Halo 1.3.0 ``EpisodeGrade``.

    - ``objective`` is strictly bounded in ``[0.0, 1.0]`` (maps to ``EpisodeGrade.objective``).
    - ``safety_shaping`` is in ``[-1.0, 0.0]`` (maps to ``EpisodeGrade.shaping["clinical_safety_shaping"]``).
    - ``total_reward`` equals ``objective + safety_shaping``.
    """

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
    details: dict[str, Any] = field(default_factory=dict)
