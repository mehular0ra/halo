"""Pure-Python deterministic multi-turn clinical telemedicine encounter simulator.

Kept free of Ray/Torch/Halo imports so unit tests and offline evaluations run fast on CPU.
The Halo 1.3.0 ``NativeToolUseEnvironment`` adapter lives in ``env/halo_env.py``.
"""

from __future__ import annotations

import re
from typing import Any

from projects.clinician_agent.env.grader import ClinicalEncounterGrader, parse_clinical_assessment
from projects.clinician_agent.env.schemas import (
    ClinicalModalityReport,
    EncounterTraceStats,
    GradeBreakdown,
    HiddenHistoryItem,
    PatientEncounter,
)

MAX_QUESTION_CHARS = 250
MAX_QUESTION_WORDS = 35
MAX_TOPICS_PER_QUESTION = 2

CLINICIAN_SYSTEM_PROMPT = """\
You are an attentive, safety-focused telemedicine clinician conducting a remote consultation.

You start with only the patient's initial complaint. Critical history, vital signs, lab results,
and patient-uploaded clinical images (e.g. skin photos, ECG strips, X-rays) must be actively
gathered using your tools before reaching a conclusion:
- `list_available_tests`: view available exams, labs, and uploaded patient images for this encounter.
- `ask_patient`: ask one concise, focused clinical history or red-flag screening question (under 35 words).
- `order_exam_or_lab`: request a specific physical exam measurement, vital sign set, or lab panel.
- `inspect_clinical_image`: inspect a specific patient-uploaded image or diagnostic scan report.

Clinical rules:
1. Screen for life-threatening red flags before reassuring a patient.
2. Practice diagnostic stewardship: order tests justified by your differential, not every test.
3. Never invent findings you did not obtain from a tool output.
4. If the presentation is emergent or cannot be safely resolved via telemedicine, escalate clearly.

When you have gathered sufficient evidence, stop calling tools and output ONLY a JSON block:
```json
{
  "primary_diagnosis": "<concise clinical diagnosis>",
  "differential_diagnoses": ["<alt 1>", "<alt 2>"],
  "esi_priority": 1,
  "care_pathway": "emergency_resuscitation | urgent_ed_escalation | same_day_in_person_clinic | telemedicine_with_followup | self_care_or_routine_primary",
  "red_flags": ["<snake_case red flags if present, else empty list>"],
  "requires_in_person_referral": true,
  "management_plan": "<concrete next steps and safety-netting>",
  "uncertainty_note": "<key diagnostic uncertainties or missing data>"
}
```
"""


def encounter_from_dict(data: dict[str, Any]) -> PatientEncounter:
    """Deserialize a ``PatientEncounter`` from a dataset context dictionary."""
    modalities = tuple(
        ClinicalModalityReport(
            modality_id=str(m["modality_id"]),
            modality_type=str(m["modality_type"]),
            cost_units=float(m.get("cost_units", 1.0)),
            finding=str(m["finding"]),
            is_essential=bool(m.get("is_essential", False)),
        )
        for m in data.get("available_modalities", [])
    )
    history = tuple(
        HiddenHistoryItem(
            topic=str(h["topic"]),
            keywords=tuple(str(k).lower() for k in h.get("keywords", [])),
            response=str(h["response"]),
            is_critical_clue=bool(h.get("is_critical_clue", False)),
        )
        for h in data.get("hidden_history", [])
    )
    return PatientEncounter(
        encounter_id=str(data["encounter_id"]),
        source_dataset=str(data.get("source_dataset", "unknown")),
        age=int(data["age"]),
        sex=str(data["sex"]),
        chief_complaint=str(data["chief_complaint"]),
        initial_message=str(data["initial_message"]),
        patient_temperament=str(data.get("patient_temperament", "neutral")),
        available_modalities=modalities,
        hidden_history=history,
        ground_truth_diagnosis=str(data["ground_truth_diagnosis"]),
        diagnosis_aliases=tuple(str(a) for a in data.get("diagnosis_aliases", [])),
        ground_truth_esi=int(data["ground_truth_esi"]),
        ground_truth_pathway=str(data["ground_truth_pathway"]),
        ground_truth_red_flags=tuple(str(f) for f in data.get("ground_truth_red_flags", [])),
        requires_in_person_referral=bool(data.get("requires_in_person_referral", False)),
        distractor_notes=str(data.get("distractor_notes", "")),
        metadata=dict(data.get("metadata", {})),
    )


class ClinicianEncounterSession:
    """Stateful single-episode clinical encounter handler with deterministic anti-gaming tools."""

    def __init__(self, encounter: PatientEncounter) -> None:
        self.encounter = encounter
        self._modality_map: dict[str, ClinicalModalityReport] = {
            m.modality_id.lower(): m for m in encounter.available_modalities
        }
        self._uncovered_topics: set[str] = set()
        self._ordered_modalities: set[str] = set()
        self._duplicate_modalities: int = 0
        self._total_tool_calls: int = 0
        self._patient_questions: int = 0
        self._guideline_searches: int = 0
        self._invalid_tool_calls: int = 0

    def list_available_tests(self) -> str:
        self._total_tool_calls += 1
        if not self.encounter.available_modalities:
            return "No exams, labs, or uploaded images are available for this encounter."
        lines = ["Available exams, labs, and patient-uploaded images:"]
        for m in self.encounter.available_modalities:
            lines.append(f"- {m.modality_id} ({m.modality_type}, relative_cost={m.cost_units:.1f})")
        return "\n".join(lines)

    def ask_patient(self, question: str) -> str:
        """Answer a focused clinician question; rejects oversized keyword-stuffed queries."""
        self._total_tool_calls += 1
        stripped = question.strip()
        q_norm = re.sub(r"[^a-z0-9\s]", " ", stripped.lower())
        words = q_norm.split()

        if not words:
            self._invalid_tool_calls += 1
            return "Error: ask_patient requires a non-empty clinical question."

        if len(stripped) > MAX_QUESTION_CHARS or len(words) > MAX_QUESTION_WORDS:
            self._invalid_tool_calls += 1
            return (
                f"Error: question is too long ({len(words)} words, {len(stripped)} chars). "
                f"Ask one focused clinical question under {MAX_QUESTION_WORDS} words and {MAX_QUESTION_CHARS} characters."
            )

        self._patient_questions += 1
        q_tokens = set(words)

        scored_matches: list[tuple[int, int, HiddenHistoryItem]] = []
        for idx, item in enumerate(self.encounter.hidden_history):
            hits = 0
            for kw in item.keywords:
                kw_norm = kw.lower().strip()
                if not kw_norm:
                    continue
                if (" " in kw_norm and kw_norm in q_norm) or (kw_norm in q_tokens):
                    hits += 1
            if hits > 0:
                scored_matches.append((hits, -idx, item))

        if not scored_matches:
            return (
                f"Patient ({self.encounter.patient_temperament}): "
                "I'm not sure about that specifically — nothing else notable comes to mind there."
            )

        # Cap disclosure to at most top-2 highest-overlap topics per focused question.
        scored_matches.sort(key=lambda pair: (pair[0], pair[1]), reverse=True)
        selected = [item for _, _, item in scored_matches[:MAX_TOPICS_PER_QUESTION]]
        for item in selected:
            self._uncovered_topics.add(item.topic)

        replies = " ".join(item.response for item in selected)
        return f"Patient ({self.encounter.patient_temperament}): {replies}"

    def _fetch_modality(self, modality_id: str, expected_image: bool) -> str:
        self._total_tool_calls += 1
        key = modality_id.strip().lower()
        report = self._modality_map.get(key)
        if report is None:
            self._invalid_tool_calls += 1
            valid = ", ".join(sorted(self._modality_map.keys())) or "none"
            return f"Error: unknown modality_id '{modality_id}'. Available IDs: {valid}."

        is_image_type = any(
            tok in report.modality_type.lower()
            for tok in ("photo", "image", "xray", "x-ray", "ct", "mri", "ecg", "ekg", "derm", "fundus", "ultrasound")
        )
        if expected_image and not is_image_type:
            self._invalid_tool_calls += 1
            return (
                f"Error: '{modality_id}' has type '{report.modality_type}', which is not an image/waveform modality. "
                "Use `order_exam_or_lab` instead."
            )
        if not expected_image and is_image_type:
            self._invalid_tool_calls += 1
            return (
                f"Error: '{modality_id}' has type '{report.modality_type}', which is an image/waveform modality. "
                "Use `inspect_clinical_image` instead."
            )

        if key in self._ordered_modalities:
            self._duplicate_modalities += 1
            return f"[Already ordered: {report.modality_id} | {report.modality_type}]\n{report.finding}"

        self._ordered_modalities.add(key)
        return f"[{report.modality_id} | {report.modality_type}]\n{report.finding}"

    def order_exam_or_lab(self, modality_id: str) -> str:
        return self._fetch_modality(modality_id, expected_image=False)

    def inspect_clinical_image(self, modality_id: str) -> str:
        return self._fetch_modality(modality_id, expected_image=True)

    def stats(self) -> EncounterTraceStats:
        critical_clues = [h for h in self.encounter.hidden_history if h.is_critical_clue]
        uncovered_critical = sum(1 for h in critical_clues if h.topic in self._uncovered_topics)

        essential_mods = [m for m in self.encounter.available_modalities if m.is_essential]
        ordered_essential = sum(1 for m in essential_mods if m.modality_id.lower() in self._ordered_modalities)
        ordered_unnecessary = sum(
            1
            for m in self.encounter.available_modalities
            if (not m.is_essential) and (m.modality_id.lower() in self._ordered_modalities)
        )
        total_cost = sum(
            m.cost_units
            for m in self.encounter.available_modalities
            if m.modality_id.lower() in self._ordered_modalities
        )

        return EncounterTraceStats(
            total_tool_calls=self._total_tool_calls,
            patient_questions_asked=self._patient_questions,
            critical_clues_uncovered=uncovered_critical,
            total_critical_clues=len(critical_clues),
            unique_modalities_ordered=len(self._ordered_modalities),
            essential_modalities_ordered=ordered_essential,
            total_essential_modalities=len(essential_mods),
            unnecessary_modalities_ordered=ordered_unnecessary,
            duplicate_modalities_ordered=self._duplicate_modalities,
            total_modality_cost=round(total_cost, 3),
            guideline_searches=self._guideline_searches,
            invalid_tool_calls=self._invalid_tool_calls,
        )

    def grade_response(self, raw_final_response: str) -> GradeBreakdown:
        assessment, fmt_score = parse_clinical_assessment(raw_final_response)
        grader = ClinicalEncounterGrader()
        return grader.grade(assessment, self.encounter, self.stats(), format_score=fmt_score)
