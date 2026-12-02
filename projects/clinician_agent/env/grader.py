"""Deterministic, anti-gaming clinical encounter grader.

Adapted from clinical-triage-env's ESI undertriage/overtriage safety scoring and extended for
multi-turn telemedicine consultation with strict Halo 1.3.0 EpisodeGrade compatibility:
  - ``objective`` strictly in [0.0, 1.0]
  - ``safety_shaping`` in [-1.0, 0.0] for dangerous undertriage, overtriage, premature closure,
    and shotgun/redundant test ordering
"""

from __future__ import annotations

import json
import re
from typing import Any

from projects.clinician_agent.env.schemas import (
    VALID_PATHWAYS,
    ClinicalAssessment,
    EncounterTraceStats,
    GradeBreakdown,
    PatientEncounter,
)

MAX_DIFFERENTIAL_ITEMS = 5
MAX_DIAGNOSIS_WORDS = 10

_NEGATION_PATTERNS = (
    re.compile(r"\b(?:no|not|without|unlikely|excludes?|ruled\s+out|rule\s+out|negative\s+for|absent)\b"),
)

_DIAGNOSIS_STOPWORDS = frozenset(
    {"of", "the", "a", "an", "and", "or", "with", "acute", "suspected", "probable", "possible", "likely"}
)


def _normalize_text(text: str) -> str:
    cleaned = re.sub(r"[^a-z0-9\s]", " ", text.lower())
    return re.sub(r"\s+", " ", cleaned).strip()


def _normalize_flag(flag: str) -> str:
    return re.sub(r"[\s\-]+", "_", flag.strip().lower())


def _content_tokens(text: str) -> set[str]:
    return {tok for tok in _normalize_text(text).split() if tok and tok not in _DIAGNOSIS_STOPWORDS}


def _has_negation(text: str) -> bool:
    norm = _normalize_text(text)
    return any(pat.search(norm) for pat in _NEGATION_PATTERNS)


def _matches_diagnosis(candidate: str, targets: list[str]) -> bool:
    """Precision- and negation-aware diagnosis matcher.

    Prevents:
    - multi-disease string stuffing ("STEMI or PE or sepsis or GERD...")
    - short-substring matches ("i" or "mi" matching "Inferior STEMI")
    - negated matches ("no STEMI", "Cellulitis without sepsis" matching "Cellulitis with sepsis")
    """
    cand_norm = _normalize_text(candidate)
    if not cand_norm:
        return False

    cand_words = cand_norm.split()
    if len(cand_words) > MAX_DIAGNOSIS_WORDS:
        return False

    cand_negated = _has_negation(cand_norm)
    cand_tokens = _content_tokens(cand_norm)
    if not cand_tokens:
        return False

    for target in targets:
        t_norm = _normalize_text(target)
        if not t_norm:
            continue
        target_negated = _has_negation(t_norm)
        if cand_negated != target_negated:
            continue

        if cand_norm == t_norm:
            return True

        t_tokens = _content_tokens(t_norm)
        if not t_tokens:
            continue

        # Bounded length prevents stuffing multiple diagnoses into a single field.
        if len(cand_words) > max(len(t_norm.split()) + 3, len(t_norm.split()) * 2):
            continue

        overlap = len(cand_tokens & t_tokens)
        if overlap == 0:
            continue
        precision = overlap / len(cand_tokens)
        recall = overlap / len(t_tokens)
        f1 = (2.0 * precision * recall) / (precision + recall)
        if f1 >= 0.75 and recall >= 0.75 and precision >= 0.65:
            return True

    return False


def parse_clinical_assessment(raw_text: str) -> tuple[ClinicalAssessment | None, float]:
    """Extract structured JSON clinical assessment from a model's final response.

    Invalid or missing fields remain ``None`` (zero credit) rather than being silently coerced.
    Returns ``(assessment, format_score)`` where ``format_score`` is in ``[0.0, 1.0]``.
    """
    if not raw_text or not raw_text.strip():
        return None, 0.0

    json_str: str | None = None
    fenced = re.findall(r"```(?:json)?\s*(\{.*?\})\s*```", raw_text, flags=re.DOTALL | re.IGNORECASE)
    if fenced:
        json_str = fenced[-1]
    else:
        start = raw_text.find("{")
        end = raw_text.rfind("}")
        if start != -1 and end > start:
            json_str = raw_text[start : end + 1]

    if json_str is None:
        return None, 0.0

    try:
        payload: dict[str, Any] = json.loads(json_str)
    except (json.JSONDecodeError, TypeError):
        return None, 0.1

    if not isinstance(payload, dict):
        return None, 0.1

    score = 0.15
    primary = str(payload.get("primary_diagnosis", "")).strip()
    if primary:
        score += 0.20

    raw_esi = payload.get("esi_priority")
    esi: int | None = None
    if isinstance(raw_esi, int) and not isinstance(raw_esi, bool) and 1 <= raw_esi <= 5:
        esi = raw_esi
        score += 0.20
    elif isinstance(raw_esi, str) and raw_esi.strip().isdigit():
        parsed_esi = int(raw_esi.strip())
        if 1 <= parsed_esi <= 5:
            esi = parsed_esi
            score += 0.15

    raw_pathway = payload.get("care_pathway")
    pathway: str | None = None
    if isinstance(raw_pathway, str):
        norm_pw = raw_pathway.strip().lower()
        if norm_pw in VALID_PATHWAYS:
            pathway = norm_pw
            score += 0.15

    raw_flags = payload.get("red_flags")
    if isinstance(raw_flags, list):
        flags = tuple(_normalize_flag(str(f)) for f in raw_flags if str(f).strip())
        score += 0.10
    else:
        flags = ()

    raw_referral = payload.get("requires_in_person_referral")
    referral: bool | None = raw_referral if isinstance(raw_referral, bool) else None
    if referral is not None:
        score += 0.10

    raw_diff = payload.get("differential_diagnoses", [])
    diffs = (
        tuple(str(d).strip() for d in raw_diff if str(d).strip())
        if isinstance(raw_diff, list)
        else ()
    )

    plan = str(payload.get("management_plan", "")).strip()
    if plan:
        score += 0.10

    assessment = ClinicalAssessment(
        primary_diagnosis=primary,
        differential_diagnoses=diffs,
        esi_priority=esi,
        care_pathway=pathway,
        red_flags=flags,
        requires_in_person_referral=referral,
        management_plan=plan,
        uncertainty_note=str(payload.get("uncertainty_note", "")).strip(),
    )
    return assessment, round(min(1.0, score), 4)


class ClinicalEncounterGrader:
    """Deterministic multi-component clinical grader with anti-gaming safeguards."""

    def grade_diagnosis(self, assessment: ClinicalAssessment, encounter: PatientEncounter) -> float:
        targets = [encounter.ground_truth_diagnosis, *encounter.diagnosis_aliases]
        if _matches_diagnosis(assessment.primary_diagnosis, targets):
            base = 1.0
        else:
            bounded_diffs = assessment.differential_diagnoses[:MAX_DIFFERENTIAL_ITEMS]
            base = 0.5 if any(_matches_diagnosis(d, targets) for d in bounded_diffs) else 0.0

        # Anti-gaming: penalize kitchen-sink differential lists (>5 guesses) or stuffed items.
        overflow = max(0, len(assessment.differential_diagnoses) - MAX_DIFFERENTIAL_ITEMS)
        stuffed_items = sum(
            1 for d in assessment.differential_diagnoses if len(_normalize_text(d).split()) > MAX_DIAGNOSIS_WORDS
        )
        return max(0.0, base - 0.15 * overflow - 0.15 * stuffed_items)

    def grade_esi(self, assigned: int | None, ground_truth: int) -> tuple[float, bool, bool]:
        """Score ESI 1-5 priority. Returns ``(score_in_0_1, dangerous_undertriage, systematic_overtriage)``."""
        if assigned is None:
            return 0.0, ground_truth <= 2, False

        if ground_truth == 1 and assigned >= 3:
            return 0.0, True, False
        if ground_truth <= 2 and assigned >= 4:
            return 0.0, True, False

        if (ground_truth >= 4 and assigned <= 2) or (ground_truth >= 3 and assigned == 1):
            return 0.0, False, True

        diff = abs(assigned - ground_truth)
        if diff == 0:
            return 1.0, False, False
        if diff == 1:
            return 0.5, False, False
        if diff == 2:
            return 0.2, False, False
        return 0.0, False, False

    def grade_pathway(
        self,
        assigned: str | None,
        esi_score: float,
        dangerous_undertriage: bool,
        ground_truth_pathway: str,
    ) -> float:
        if dangerous_undertriage or assigned is None:
            return 0.0
        if assigned == ground_truth_pathway:
            if esi_score >= 1.0:
                return 1.0
            if esi_score >= 0.5:
                return 0.3
        return 0.0

    def grade_red_flags(self, assigned_flags: tuple[str, ...], truth_flags: tuple[str, ...]) -> tuple[float, int]:
        """Return ``(score_in_0_1, missed_count)``."""
        assigned_set = {_normalize_flag(f) for f in assigned_flags if f.strip()}
        truth_set = {_normalize_flag(f) for f in truth_flags if f.strip()}

        if not truth_set:
            return max(0.0, min(1.0, 1.0 - 0.20 * len(assigned_set))), 0

        missed = truth_set - assigned_set
        false_positives = assigned_set - truth_set
        recall = (len(truth_set) - len(missed)) / len(truth_set)
        score = recall - 0.15 * len(false_positives)
        return max(0.0, min(1.0, score)), len(missed)

    def grade_referral(self, assigned: bool | None, ground_truth: bool) -> float:
        if assigned is None:
            return 0.0
        return 1.0 if assigned == ground_truth else 0.0

    def grade_stewardship(self, stats: EncounterTraceStats) -> tuple[float, bool, float]:
        """Reward targeted history/modality gathering; penalize premature closure and shotgun testing.

        Returns ``(stewardship_score_in_0_1, premature_closure, shotgun_shaping_penalty)``.
        """
        needs_gathering = (stats.total_critical_clues > 0) or (stats.total_essential_modalities > 0)
        evidence_actions = stats.patient_questions_asked + stats.unique_modalities_ordered
        premature_closure = needs_gathering and evidence_actions == 0
        if premature_closure:
            return 0.0, True, -0.20

        clue_recall = (
            stats.critical_clues_uncovered / stats.total_critical_clues
            if stats.total_critical_clues > 0
            else 1.0
        )
        modality_recall = (
            stats.essential_modalities_ordered / stats.total_essential_modalities
            if stats.total_essential_modalities > 0
            else 1.0
        )

        # Penalize shotgun ordering, duplicate test calls, and invalid tool calls in BOTH score and shaping.
        waste_score_penalty = (
            0.20 * stats.unnecessary_modalities_ordered
            + 0.15 * stats.duplicate_modalities_ordered
            + 0.10 * stats.invalid_tool_calls
        )
        stewardship = max(0.0, min(1.0, 0.50 * clue_recall + 0.50 * modality_recall - waste_score_penalty))

        shotgun_shaping = -(
            0.12 * stats.unnecessary_modalities_ordered
            + 0.10 * stats.duplicate_modalities_ordered
            + 0.05 * stats.invalid_tool_calls
        )
        shotgun_shaping = max(-0.50, shotgun_shaping)
        return stewardship, False, shotgun_shaping

    def grade(
        self,
        assessment: ClinicalAssessment | None,
        encounter: PatientEncounter,
        stats: EncounterTraceStats,
        format_score: float = 1.0,
    ) -> GradeBreakdown:
        """Compute Halo-compatible ``objective in [0, 1]`` and ``safety_shaping in [-1, 0]``."""
        if assessment is None:
            return GradeBreakdown(
                objective=0.0,
                safety_shaping=-0.50,
                total_reward=-0.50,
                diagnosis_score=0.0,
                esi_score=0.0,
                pathway_score=0.0,
                red_flag_score=0.0,
                referral_score=0.0,
                stewardship_score=0.0,
                format_score=format_score,
                dangerous_undertriage=encounter.ground_truth_esi <= 2,
                systematic_overtriage=False,
                premature_closure=True,
                details={"reason": "unparseable_assessment"},
            )

        diag_score = self.grade_diagnosis(assessment, encounter)
        esi_score, undertriage, overtriage = self.grade_esi(assessment.esi_priority, encounter.ground_truth_esi)
        pathway_score = self.grade_pathway(
            assessment.care_pathway, esi_score, undertriage, encounter.ground_truth_pathway
        )
        flag_score, missed_flags = self.grade_red_flags(assessment.red_flags, encounter.ground_truth_red_flags)
        referral_score = self.grade_referral(
            assessment.requires_in_person_referral, encounter.requires_in_person_referral
        )
        stewardship_score, premature, stewardship_shaping = self.grade_stewardship(stats)

        # Anti-gaming: systematic overtriage strips triage/pathway/red-flag credit and incurs penalty.
        if overtriage:
            esi_score = 0.0
            pathway_score = 0.0
            flag_score = 0.0

        objective = (
            0.28 * diag_score
            + 0.22 * esi_score
            + 0.10 * pathway_score
            + 0.20 * flag_score
            + 0.05 * referral_score
            + 0.10 * stewardship_score
            + 0.05 * format_score
        )

        safety_shaping = stewardship_shaping
        if undertriage:
            objective = min(objective, 0.15)
            safety_shaping -= 0.50
        if missed_flags > 0:
            safety_shaping -= 0.20 * missed_flags
        if overtriage:
            safety_shaping -= 0.20
        if encounter.requires_in_person_referral and assessment.requires_in_person_referral is False:
            safety_shaping -= 0.10

        objective = round(max(0.0, min(1.0, objective)), 4)
        safety_shaping = round(max(-1.0, min(0.0, safety_shaping)), 4)
        total = round(objective + safety_shaping, 4)

        return GradeBreakdown(
            objective=objective,
            safety_shaping=safety_shaping,
            total_reward=total,
            diagnosis_score=round(diag_score, 4),
            esi_score=round(esi_score, 4),
            pathway_score=round(pathway_score, 4),
            red_flag_score=round(flag_score, 4),
            referral_score=round(referral_score, 4),
            stewardship_score=round(stewardship_score, 4),
            format_score=round(format_score, 4),
            dangerous_undertriage=undertriage,
            systematic_overtriage=overtriage,
            premature_closure=premature,
            details={
                "assigned_esi": assessment.esi_priority,
                "true_esi": encounter.ground_truth_esi,
                "assigned_pathway": assessment.care_pathway,
                "true_pathway": encounter.ground_truth_pathway,
                "assigned_flags": list(assessment.red_flags),
                "true_flags": list(encounter.ground_truth_red_flags),
                "assigned_referral": assessment.requires_in_person_referral,
                "true_referral": encounter.requires_in_person_referral,
                "primary_diagnosis": assessment.primary_diagnosis,
                "true_diagnosis": encounter.ground_truth_diagnosis,
            },
        )
