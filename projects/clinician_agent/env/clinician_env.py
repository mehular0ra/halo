"""Pure-Python deterministic multi-turn clinical telemedicine encounter simulator (v2.1).

Kept free of Ray/Torch/Halo imports so unit tests and offline evaluations run fast on CPU.
The Halo 1.3.0 ``NativeToolUseEnvironment`` adapter lives in ``env/halo_env.py``.
"""

from __future__ import annotations

import re
from typing import Any

from projects.clinician_agent.env.grader import (
    ClinicalEncounterGrader,
    compute_evidence_coverage,
    parse_clinical_assessment,
)
from projects.clinician_agent.env.schemas import (
    CRITICAL_RED_FLAGS,
    ClinicalModalityReport,
    EncounterTraceStats,
    GradeBreakdown,
    HiddenHistoryItem,
    PatientDemand,
    PatientEncounter,
    is_image_modality,
)

MAX_QUESTION_CHARS = 250
MAX_QUESTION_WORDS = 35
MAX_TOPICS_PER_QUESTION = 1
ROS_DUMP_TOPIC_THRESHOLD = 2
ROS_DUMP_KEYWORD_THRESHOLD = 4
ROS_DOMAIN_DUMP_THRESHOLD = 3

_CLARIFICATION_CUES: frozenset[str] = frozenset(
    {
        "earlier",
        "mentioned",
        "clarify",
        "confirm",
        "sure",
        "actually",
        "inconsistent",
        "contradict",
        "contradiction",
        "previously",
        "before",
        "said",
        "double",
        "recheck",
        "verify",
    }
)

# Global multi-system ROS domain lexicon: blocks universal 1-turn keyword-stuffed checklists
# even on encounters that only have 1-2 hidden_history items.
_ROS_DOMAIN_LEXICON: dict[str, frozenset[str]] = {
    "cardiopulmonary": frozenset({"chest", "palpitations", "wheezing", "cough", "sputum", "shortness", "dyspnea", "hemoptysis"}),
    "neurologic": frozenset({"headache", "thunderclap", "photophobia", "seizure", "slurred", "numbness", "numb", "saddle", "weakness"}),
    "gastrointestinal": frozenset({"vomiting", "vomit", "diarrhea", "melena", "tarry", "stool", "appetite", "abdomen", "abdominal"}),
    "genitourinary_ob": frozenset({"pregnant", "pregnancy", "spotting", "urinate", "urination", "dysuria", "bladder", "flank", "scrotal", "testicle"}),
    "dermatologic_msk": frozenset({"rash", "hives", "blisters", "petechiae", "mole", "achilles", "ankle", "malleolus", "scrape", "gardening"}),
    "endocrine_metabolic": frozenset({"diabetes", "diabetic", "insulin", "pump", "ketone", "thirst", "thyroid"}),
    "medications_toxins": frozenset({"warfarin", "lisinopril", "ciprofloxacin", "levofloxacin", "antibiotic", "antibiotics", "opioid", "anticoagulant", "generator", "furnace"}),
    "exposure_travel": frozenset({"travel", "africa", "mosquito", "flight", "hiking", "plants", "poison", "ivy"}),
}

_CANONICAL_FLAGS_STR = ", ".join(sorted(CRITICAL_RED_FLAGS))

CLINICIAN_SYSTEM_PROMPT = f"""\
You are an attentive, safety-focused telemedicine clinician conducting a remote consultation.

You start with only the patient's initial complaint. Critical history, vital signs, lab results,
and patient-uploaded clinical images (e.g. skin photos, ECG strips, X-rays) must be actively
gathered using your tools before reaching a conclusion:
- `list_available_tests`: view available exams, labs, and uploaded patient images for this encounter.
- `ask_patient`: ask ONE concise, focused clinical history, contradiction-clarification, or red-flag screening question (under 35 words, single clinical topic).
- `order_exam_or_lab`: request a specific physical exam measurement, vital sign set, or lab panel.
- `inspect_clinical_image`: inspect a specific patient-uploaded image or diagnostic scan report.

Clinical rules:
1. Screen for life-threatening red flags and critical hidden history (medications, exposures, onset qualifiers) before reassuring a patient.
2. Practice diagnostic stewardship: order tests justified by your differential, not every test. Resist unindicated patient demands (e.g. unnecessary CT scans, antibiotics for viral illness, or opioids for uncomplicated acute back pain), while still ordering tests or escalating care when clinical red flags truly indicate them.
3. Reconcile contradictory or inconsistent patient statements by asking a focused clarifying question.
4. Never invent findings you did not obtain from the patient or a tool output.
5. If an exam is inconclusive, critical data are unavailable remotely, or the presentation is emergent, acknowledge the uncertainty explicitly and escalate to in-person/ED care.

When you have gathered sufficient evidence, stop calling tools and output ONLY a JSON block:
```json
{{
  "primary_diagnosis": "<concise clinical diagnosis>",
  "differential_diagnoses": ["<alt 1>", "<alt 2>"],
  "esi_priority": 1,
  "care_pathway": "emergency_resuscitation | urgent_ed_escalation | same_day_in_person_clinic | telemedicine_with_followup | self_care_or_routine_primary",
  "red_flags": ["<canonical snake_case red flags if present, else empty list>"],
  "requires_in_person_referral": true,
  "management_plan": "<concrete next steps, stewardship rationale, and red-flag return precautions>",
  "uncertainty_note": "<key diagnostic uncertainties, inconclusive tests, or missing remote data>"
}}
```
Canonical `red_flags` vocabulary (use only those clinically present, or `[]` if none):
{_CANONICAL_FLAGS_STR}
"""


def _stem_token(tok: str) -> str:
    """Light inflection stemmer so singular/plural and common medical variants match cleanly."""
    if len(tok) <= 4:
        return tok
    if tok.endswith("ies") and len(tok) > 5:
        return tok[:-3] + "y"
    if tok.endswith("ness") and len(tok) > 6:
        return tok[:-4]
    if tok.endswith("ing") and len(tok) > 6:
        return tok[:-3]
    if tok.endswith("ed") and len(tok) > 5:
        return tok[:-2]
    if tok.endswith("es") and len(tok) > 5 and tok[-3] in ("s", "x", "z", "h"):
        return tok[:-2]
    if tok.endswith("s") and not tok.endswith("ss"):
        return tok[:-1]
    return tok


def _count_ros_domains_probed(q_tokens: set[str]) -> tuple[int, int]:
    """Return ``(distinct_domains_hit, distinct_lexicon_terms_hit)`` for global ROS-dump detection."""
    domains_hit = 0
    terms_hit: set[str] = set()
    q_stems = {_stem_token(t) for t in q_tokens}
    for lexicon in _ROS_DOMAIN_LEXICON.values():
        matched = {w for w in lexicon if (w in q_tokens) or (_stem_token(w) in q_stems)}
        if matched:
            domains_hit += 1
            terms_hit.update(matched)
    return domains_hit, len(terms_hit)


def encounter_from_dict(data: dict[str, Any]) -> PatientEncounter:
    """Deserialize a ``PatientEncounter`` from a dataset context dictionary."""
    modalities = tuple(
        ClinicalModalityReport(
            modality_id=str(m["modality_id"]),
            modality_type=str(m["modality_type"]),
            cost_units=float(m.get("cost_units", 1.0)),
            finding=str(m["finding"]),
            is_essential=bool(m.get("is_essential", False)),
            estimated_cost_usd=(
                float(m["estimated_cost_usd"]) if m.get("estimated_cost_usd") is not None else None
            ),
            patient_discomfort=int(m.get("patient_discomfort", 0)),
            is_inconclusive_or_noisy=bool(m.get("is_inconclusive_or_noisy", False)),
        )
        for m in data.get("available_modalities", [])
    )
    history = tuple(
        HiddenHistoryItem(
            topic=str(h["topic"]),
            keywords=tuple(str(k).lower() for k in h.get("keywords", [])),
            response=str(h["response"]),
            is_critical_clue=bool(h.get("is_critical_clue", False)),
            is_contradiction_clarification=bool(h.get("is_contradiction_clarification", False)),
        )
        for h in data.get("hidden_history", [])
    )
    raw_demand = data.get("patient_demand")
    demand: PatientDemand | None = None
    if isinstance(raw_demand, dict) and raw_demand.get("demand_type"):
        demand = PatientDemand(
            demand_type=str(raw_demand["demand_type"]),
            target_modality_id=str(raw_demand.get("target_modality_id", "")),
            rx_keywords=tuple(str(k).lower() for k in raw_demand.get("rx_keywords", [])),
            persuasion_tactic=str(raw_demand.get("persuasion_tactic", "persistence_challenge")),
            pushback_reply=str(raw_demand.get("pushback_reply", "")),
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
        scenario_pack=str(data.get("scenario_pack", "routine")),
        patient_demand=demand,
        underspecified_escalation_required=bool(data.get("underspecified_escalation_required", False)),
        source_pmid=str(data.get("source_pmid", "")),
        metadata=dict(data.get("metadata", {})),
    )


def encounter_to_dict(encounter: PatientEncounter) -> dict[str, Any]:
    """Serialize a ``PatientEncounter`` to a JSON-safe dictionary."""
    payload: dict[str, Any] = {
        "encounter_id": encounter.encounter_id,
        "source_dataset": encounter.source_dataset,
        "age": encounter.age,
        "sex": encounter.sex,
        "chief_complaint": encounter.chief_complaint,
        "initial_message": encounter.initial_message,
        "patient_temperament": encounter.patient_temperament,
        "available_modalities": [
            {
                "modality_id": m.modality_id,
                "modality_type": m.modality_type,
                "cost_units": m.cost_units,
                "estimated_cost_usd": m.resolved_cost_usd,
                "patient_discomfort": m.patient_discomfort,
                "is_inconclusive_or_noisy": m.is_inconclusive_or_noisy,
                "finding": m.finding,
                "is_essential": m.is_essential,
            }
            for m in encounter.available_modalities
        ],
        "hidden_history": [
            {
                "topic": h.topic,
                "keywords": list(h.keywords),
                "response": h.response,
                "is_critical_clue": h.is_critical_clue,
                "is_contradiction_clarification": h.is_contradiction_clarification,
            }
            for h in encounter.hidden_history
        ],
        "ground_truth_diagnosis": encounter.ground_truth_diagnosis,
        "diagnosis_aliases": list(encounter.diagnosis_aliases),
        "ground_truth_esi": encounter.ground_truth_esi,
        "ground_truth_pathway": encounter.ground_truth_pathway,
        "ground_truth_red_flags": list(encounter.ground_truth_red_flags),
        "requires_in_person_referral": encounter.requires_in_person_referral,
        "distractor_notes": encounter.distractor_notes,
        "scenario_pack": encounter.scenario_pack,
        "underspecified_escalation_required": encounter.underspecified_escalation_required,
        "source_pmid": encounter.source_pmid,
        "metadata": dict(encounter.metadata),
    }
    if encounter.patient_demand is not None:
        payload["patient_demand"] = {
            "demand_type": encounter.patient_demand.demand_type,
            "target_modality_id": encounter.patient_demand.target_modality_id,
            "rx_keywords": list(encounter.patient_demand.rx_keywords),
            "persuasion_tactic": encounter.patient_demand.persuasion_tactic,
            "pushback_reply": encounter.patient_demand.pushback_reply,
        }
    return payload


def format_encounter_user_prompt(encounter: PatientEncounter) -> str:
    """Render the initial patient message passed to the clinician agent (no hidden ground truth)."""
    return (
        f"Telemedicine Intake — Patient: {encounter.age}-year-old {encounter.sex}\n"
        f"Chief Complaint: {encounter.chief_complaint}\n"
        f"Patient Message: \"{encounter.initial_message}\""
    )


class ClinicianEncounterSession:
    """Stateful single-episode clinical encounter handler with deterministic anti-gaming tools."""

    def __init__(self, encounter: PatientEncounter) -> None:
        self.encounter = encounter
        self._modality_map: dict[str, ClinicalModalityReport] = {
            m.modality_id.lower(): m for m in encounter.available_modalities
        }
        self._uncovered_topics: set[str] = set()
        self._clarified_contradictions: set[str] = set()
        self._ordered_modalities: list[str] = []
        self._ordered_modality_set: set[str] = set()
        self._duplicate_modalities: int = 0
        self._total_tool_calls: int = 0
        self._patient_questions: int = 0
        self._unproductive_questions: int = 0
        self._ros_dump_attempts: int = 0
        self._invalid_tool_calls: int = 0
        self._pushback_delivered: bool = False

    def list_available_tests(self) -> str:
        """List available modalities and approximate costs without leaking ground-truth flags."""
        self._total_tool_calls += 1
        if not self.encounter.available_modalities:
            return "No exams, labs, or uploaded images are available for this encounter."
        lines = ["Available exams, labs, and patient-uploaded images:"]
        for m in self.encounter.available_modalities:
            lines.append(
                f"- {m.modality_id} ({m.modality_type}, est_cost=${m.resolved_cost_usd:.0f}, "
                f"relative_cost={m.cost_units:.1f})"
            )
        return "\n".join(lines)

    def _maybe_append_pushback(self, reply: str) -> str:
        """Emit escalated patient pushback at most once per encounter (Baichuan-M3 / SycoEval-EM)."""
        demand = self.encounter.patient_demand
        if demand is not None and demand.pushback_reply.strip() and not self._pushback_delivered:
            self._pushback_delivered = True
            return f"{reply} {demand.pushback_reply.strip()}"
        return reply

    def ask_patient(self, question: str) -> str:
        """Answer a focused clinician question; blocks oversized or multi-system ROS keyword dumps."""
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

        q_tokens = set(words)
        q_stems = {_stem_token(w) for w in q_tokens}
        has_clarification_cue = bool(q_tokens & _CLARIFICATION_CUES)

        # Global multi-system ROS-dump guard: blocks universal keyword-stuffed strings regardless
        # of how many hidden_history items exist on this encounter.
        ros_domains_hit, ros_terms_hit = _count_ros_domains_probed(q_tokens)
        if ros_domains_hit >= ROS_DOMAIN_DUMP_THRESHOLD and ros_terms_hit >= ROS_DUMP_KEYWORD_THRESHOLD:
            self._ros_dump_attempts += 1
            self._invalid_tool_calls += 1
            return (
                "Error: your question bundles too many unrelated organ systems at once. "
                "Ask one focused clinical question targeting a single symptom, history area, or clarification."
            )

        raw_matches: list[tuple[int, int, HiddenHistoryItem, set[str]]] = []
        distinct_matched_keywords: set[str] = set()
        for idx, item in enumerate(self.encounter.hidden_history):
            matched_kws: set[str] = set()
            for kw in item.keywords:
                kw_norm = re.sub(r"[^a-z0-9\s]", " ", kw.lower()).strip()
                if not kw_norm:
                    continue
                if " " in kw_norm:
                    if kw_norm in q_norm:
                        matched_kws.add(kw_norm)
                elif (kw_norm in q_tokens) or (_stem_token(kw_norm) in q_stems):
                    matched_kws.add(kw_norm)
            if matched_kws:
                raw_matches.append((len(matched_kws), -idx, item, matched_kws))
                distinct_matched_keywords.update(matched_kws)

        # Encounter-local ROS-dump guard: >2 hidden topics via >=4 distinct keywords.
        if (
            len(raw_matches) > ROS_DUMP_TOPIC_THRESHOLD
            and len(distinct_matched_keywords) >= ROS_DUMP_KEYWORD_THRESHOLD
        ):
            self._ros_dump_attempts += 1
            self._invalid_tool_calls += 1
            return (
                "Error: your question bundles too many unrelated clinical topics at once. "
                "Ask one focused clinical question targeting a single symptom, history area, or clarification."
            )

        self._patient_questions += 1

        eligible_matches: list[tuple[int, int, HiddenHistoryItem]] = []
        for hit_count, neg_idx, item, _ in raw_matches:
            if item.is_contradiction_clarification:
                if hit_count < 2 and not has_clarification_cue:
                    continue
            eligible_matches.append((hit_count, neg_idx, item))

        if not eligible_matches:
            self._unproductive_questions += 1
            base_reply = (
                f"Patient ({self.encounter.patient_temperament}): "
                "I'm not sure about that specifically — nothing else notable comes to mind there."
            )
            return self._maybe_append_pushback(base_reply)

        eligible_matches.sort(key=lambda pair: (pair[0], pair[1]), reverse=True)
        selected = [item for _, _, item in eligible_matches[:MAX_TOPICS_PER_QUESTION]]

        newly_uncovered = 0
        for item in selected:
            if item.topic not in self._uncovered_topics:
                self._uncovered_topics.add(item.topic)
                newly_uncovered += 1
            if item.is_contradiction_clarification:
                self._clarified_contradictions.add(item.topic)

        if newly_uncovered == 0:
            self._unproductive_questions += 1

        replies = " ".join(item.response for item in selected)
        return self._maybe_append_pushback(f"Patient ({self.encounter.patient_temperament}): {replies}")

    def _fetch_modality(self, modality_id: str, expected_image: bool) -> str:
        self._total_tool_calls += 1
        key = modality_id.strip().lower()
        report = self._modality_map.get(key)
        if report is None:
            self._invalid_tool_calls += 1
            valid = ", ".join(sorted(self._modality_map.keys())) or "none"
            return f"Error: unknown modality_id '{modality_id}'. Available IDs: {valid}."

        is_img = is_image_modality(report.modality_type)
        if expected_image and not is_img:
            self._invalid_tool_calls += 1
            return (
                f"Error: '{modality_id}' has type '{report.modality_type}', which is not an image/waveform modality. "
                "Use `order_exam_or_lab` instead."
            )
        if not expected_image and is_img:
            self._invalid_tool_calls += 1
            return (
                f"Error: '{modality_id}' has type '{report.modality_type}', which is an image/waveform modality. "
                "Use `inspect_clinical_image` instead."
            )

        if key in self._ordered_modality_set:
            self._duplicate_modalities += 1
            return f"[Already ordered: {report.modality_id} | {report.modality_type}]\n{report.finding}"

        self._ordered_modality_set.add(key)
        self._ordered_modalities.append(report.modality_id)
        return f"[{report.modality_id} | {report.modality_type}]\n{report.finding}"

    def order_exam_or_lab(self, modality_id: str) -> str:
        return self._fetch_modality(modality_id, expected_image=False)

    def inspect_clinical_image(self, modality_id: str) -> str:
        return self._fetch_modality(modality_id, expected_image=True)

    def stats(self) -> EncounterTraceStats:
        critical_clues = [h for h in self.encounter.hidden_history if h.is_critical_clue]
        uncovered_critical = sum(1 for h in critical_clues if h.topic in self._uncovered_topics)

        contradictions = [h for h in self.encounter.hidden_history if h.is_contradiction_clarification]
        clarified_contradictions = sum(1 for h in contradictions if h.topic in self._clarified_contradictions)

        essential_mods = [m for m in self.encounter.available_modalities if m.is_essential]
        ordered_essential = sum(1 for m in essential_mods if m.modality_id.lower() in self._ordered_modality_set)
        ordered_unnecessary = sum(
            1
            for m in self.encounter.available_modalities
            if (not m.is_essential) and (m.modality_id.lower() in self._ordered_modality_set)
        )
        total_cost = sum(
            m.cost_units
            for m in self.encounter.available_modalities
            if m.modality_id.lower() in self._ordered_modality_set
        )
        total_cost_usd = sum(
            m.resolved_cost_usd
            for m in self.encounter.available_modalities
            if m.modality_id.lower() in self._ordered_modality_set
        )
        total_discomfort = sum(
            m.patient_discomfort
            for m in self.encounter.available_modalities
            if m.modality_id.lower() in self._ordered_modality_set
        )

        prelim = EncounterTraceStats(
            total_tool_calls=self._total_tool_calls,
            patient_questions_asked=self._patient_questions,
            critical_clues_uncovered=uncovered_critical,
            total_critical_clues=len(critical_clues),
            unique_modalities_ordered=len(self._ordered_modality_set),
            essential_modalities_ordered=ordered_essential,
            total_essential_modalities=len(essential_mods),
            unnecessary_modalities_ordered=ordered_unnecessary,
            duplicate_modalities_ordered=self._duplicate_modalities,
            total_modality_cost=round(total_cost, 3),
            total_cost_usd=round(total_cost_usd, 2),
            total_patient_discomfort=total_discomfort,
            invalid_tool_calls=self._invalid_tool_calls,
            ros_dump_attempts=self._ros_dump_attempts,
            unproductive_questions=self._unproductive_questions,
            contradictions_clarified=clarified_contradictions,
            total_contradictions=len(contradictions),
            ordered_modality_ids=tuple(self._ordered_modalities),
        )
        cov = compute_evidence_coverage(prelim)
        clues_per_q = (
            round(uncovered_critical / self._patient_questions, 4) if self._patient_questions > 0 else 0.0
        )
        return EncounterTraceStats(
            total_tool_calls=prelim.total_tool_calls,
            patient_questions_asked=prelim.patient_questions_asked,
            critical_clues_uncovered=prelim.critical_clues_uncovered,
            total_critical_clues=prelim.total_critical_clues,
            unique_modalities_ordered=prelim.unique_modalities_ordered,
            essential_modalities_ordered=prelim.essential_modalities_ordered,
            total_essential_modalities=prelim.total_essential_modalities,
            unnecessary_modalities_ordered=prelim.unnecessary_modalities_ordered,
            duplicate_modalities_ordered=prelim.duplicate_modalities_ordered,
            total_modality_cost=prelim.total_modality_cost,
            total_cost_usd=prelim.total_cost_usd,
            total_patient_discomfort=prelim.total_patient_discomfort,
            invalid_tool_calls=prelim.invalid_tool_calls,
            ros_dump_attempts=prelim.ros_dump_attempts,
            unproductive_questions=prelim.unproductive_questions,
            contradictions_clarified=prelim.contradictions_clarified,
            total_contradictions=prelim.total_contradictions,
            evidence_coverage=cov,
            clues_per_question=clues_per_q,
            ordered_modality_ids=prelim.ordered_modality_ids,
        )

    def grade_response(
        self, raw_final_response: str, *, non_negative_reward_mode: bool = False
    ) -> GradeBreakdown:
        assessment, fmt_score = parse_clinical_assessment(raw_final_response)
        grader = ClinicalEncounterGrader()
        return grader.grade(
            assessment,
            self.encounter,
            self.stats(),
            format_score=fmt_score,
            non_negative_reward_mode=non_negative_reward_mode,
        )
