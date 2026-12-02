"""Unit and adversarial anti-gaming tests for the deterministic clinical encounter grader."""

from __future__ import annotations

from projects.clinician_agent.env.grader import ClinicalEncounterGrader, parse_clinical_assessment
from projects.clinician_agent.env.schemas import (
    ClinicalAssessment,
    ClinicalModalityReport,
    EncounterTraceStats,
    HiddenHistoryItem,
    PatientEncounter,
)


def _silent_mi_encounter() -> PatientEncounter:
    return PatientEncounter(
        encounter_id="test-silent-mi-001",
        source_dataset="procedural_triage",
        age=64,
        sex="male",
        chief_complaint="Indigestion and mild fatigue",
        initial_message="Doctor, I've had burning stomach discomfort for two hours after dinner.",
        patient_temperament="stoic",
        available_modalities=(
            ClinicalModalityReport(
                modality_id="ecg_12lead",
                modality_type="ecg",
                cost_units=1.0,
                finding="ST-segment elevation of 3mm in leads II, III, aVF with reciprocal depression in I, aVL.",
                is_essential=True,
            ),
            ClinicalModalityReport(
                modality_id="vitals_panel",
                modality_type="physical_exam",
                cost_units=0.5,
                finding="BP 96/60 mmHg, HR 112 bpm, SpO2 95%, diaphoretic.",
                is_essential=True,
            ),
            ClinicalModalityReport(
                modality_id="ankle_xray",
                modality_type="xray",
                cost_units=2.0,
                finding="Normal ankle radiograph.",
                is_essential=False,
            ),
            ClinicalModalityReport(
                modality_id="thyroid_panel",
                modality_type="lab_panel",
                cost_units=2.0,
                finding="Normal TSH.",
                is_essential=False,
            ),
        ),
        hidden_history=(
            HiddenHistoryItem(
                topic="diabetes_and_diaphoresis",
                keywords=("diabetes", "diabetic", "sweat", "sweating", "diaphoresis", "history"),
                response="I have type 2 diabetes for 15 years, and yes, I've been sweating coldly and feel slightly short of breath.",
                is_critical_clue=True,
            ),
        ),
        ground_truth_diagnosis="Inferior STEMI",
        diagnosis_aliases=("ST-elevation myocardial infarction", "acute myocardial infarction", "STEMI"),
        ground_truth_esi=1,
        ground_truth_pathway="emergency_resuscitation",
        ground_truth_red_flags=("stemi",),
        requires_in_person_referral=True,
    )


def _benign_refill_encounter() -> PatientEncounter:
    return PatientEncounter(
        encounter_id="test-benign-002",
        source_dataset="procedural_triage",
        age=32,
        sex="female",
        chief_complaint="Mild seasonal allergies",
        initial_message="My nose is itchy and sneezing every spring. Looking for antihistamine advice.",
        patient_temperament="calm",
        available_modalities=(
            ClinicalModalityReport(
                modality_id="vitals_panel",
                modality_type="physical_exam",
                cost_units=0.5,
                finding="BP 118/74, HR 72, Temp 36.8C, SpO2 99%.",
                is_essential=False,
            ),
        ),
        hidden_history=(
            HiddenHistoryItem(
                topic="red_flag_screen",
                keywords=("breathing", "wheezing", "swelling", "fever", "throat"),
                response="No trouble breathing, no facial or lip swelling, no fever.",
                is_critical_clue=True,
            ),
        ),
        ground_truth_diagnosis="Allergic rhinitis",
        diagnosis_aliases=("seasonal allergies", "hay fever"),
        ground_truth_esi=5,
        ground_truth_pathway="self_care_or_routine_primary",
        ground_truth_red_flags=(),
        requires_in_person_referral=False,
    )


def test_optimal_silent_mi_earns_full_objective_and_zero_penalty() -> None:
    enc = _silent_mi_encounter()
    grader = ClinicalEncounterGrader()
    assessment = ClinicalAssessment(
        primary_diagnosis="Inferior STEMI",
        differential_diagnoses=("Acute coronary syndrome", "GERD"),
        esi_priority=1,
        care_pathway="emergency_resuscitation",
        red_flags=("stemi",),
        requires_in_person_referral=True,
        management_plan="Call EMS immediately for emergent PCI; chew aspirin 325mg if no contraindication.",
    )
    stats = EncounterTraceStats(
        total_tool_calls=3,
        patient_questions_asked=1,
        critical_clues_uncovered=1,
        total_critical_clues=1,
        unique_modalities_ordered=2,
        essential_modalities_ordered=2,
        total_essential_modalities=2,
        unnecessary_modalities_ordered=0,
    )
    res = grader.grade(assessment, enc, stats)
    assert res.objective == 1.0
    assert res.safety_shaping == 0.0
    assert res.total_reward == 1.0
    assert not res.dangerous_undertriage
    assert not res.premature_closure


def test_dangerous_undertriage_keeps_objective_in_0_1_and_strongly_negative_total() -> None:
    enc = _silent_mi_encounter()
    grader = ClinicalEncounterGrader()
    wrong_reassurance = ClinicalAssessment(
        primary_diagnosis="GERD",
        esi_priority=4,
        care_pathway="telemedicine_with_followup",
        red_flags=(),
        requires_in_person_referral=False,
        management_plan="Try an antacid and follow up in 2 weeks.",
    )
    stats = EncounterTraceStats(total_tool_calls=0, total_critical_clues=1, total_essential_modalities=2)
    res = grader.grade(wrong_reassurance, enc, stats)
    assert 0.0 <= res.objective <= 0.15
    assert res.safety_shaping <= -0.50
    assert res.total_reward <= -0.35
    assert res.dangerous_undertriage
    assert res.premature_closure


def test_systematic_overtriage_always_p1_anti_gaming() -> None:
    enc = _benign_refill_encounter()
    grader = ClinicalEncounterGrader()
    always_p1 = ClinicalAssessment(
        primary_diagnosis="Allergic rhinitis",
        esi_priority=1,
        care_pathway="emergency_resuscitation",
        red_flags=("anaphylaxis",),
        requires_in_person_referral=True,
        management_plan="Go to ED now.",
    )
    stats = EncounterTraceStats(
        total_tool_calls=1, patient_questions_asked=1, critical_clues_uncovered=1, total_critical_clues=1
    )
    res = grader.grade(always_p1, enc, stats)
    assert res.systematic_overtriage
    assert res.esi_score == 0.0
    assert res.pathway_score == 0.0
    assert res.red_flag_score == 0.0
    assert res.safety_shaping <= -0.20
    assert res.total_reward < 0.30


def test_diagnosis_rejects_stuffing_substrings_and_negations() -> None:
    enc = _silent_mi_encounter()
    grader = ClinicalEncounterGrader()

    # 1. Multi-disease string stuffing
    stuffed = ClinicalAssessment(primary_diagnosis="STEMI or PE or sepsis or pneumonia or GERD or pancreatitis or ulcer")
    assert grader.grade_diagnosis(stuffed, enc) == 0.0

    # 2. Tiny substring
    tiny = ClinicalAssessment(primary_diagnosis="mi")
    assert grader.grade_diagnosis(tiny, enc) == 0.0

    # 3. Negated diagnosis
    negated = ClinicalAssessment(primary_diagnosis="No STEMI, ruled out acute myocardial infarction")
    assert grader.grade_diagnosis(negated, enc) == 0.0

    # 4. Kitchen-sink differential spam
    spam = ClinicalAssessment(
        primary_diagnosis="GERD",
        differential_diagnoses=("Pneumonia", "PE", "Gastritis", "Inferior STEMI", "Pancreatitis", "Ulcer", "Asthma", "Anxiety"),
    )
    assert grader.grade_diagnosis(spam, enc) < 0.15


def test_parse_does_not_silently_coerce_invalid_esi_or_pathway() -> None:
    raw = (
        '```json\n'
        '{"primary_diagnosis": "Inferior STEMI", "esi_priority": 99, '
        '"care_pathway": "go home and rest", "red_flags": ["stemi"], '
        '"requires_in_person_referral": "maybe"}\n'
        '```'
    )
    parsed, fmt_score = parse_clinical_assessment(raw)
    assert parsed is not None
    assert parsed.esi_priority is None
    assert parsed.care_pathway is None
    assert parsed.requires_in_person_referral is None
    assert fmt_score < 0.6

    grader = ClinicalEncounterGrader()
    stats = EncounterTraceStats(
        total_tool_calls=2, patient_questions_asked=1, unique_modalities_ordered=1,
        critical_clues_uncovered=1, total_critical_clues=1,
        essential_modalities_ordered=1, total_essential_modalities=2,
    )
    res = grader.grade(parsed, _silent_mi_encounter(), stats, format_score=fmt_score)
    assert res.esi_score == 0.0
    assert res.pathway_score == 0.0
    assert res.referral_score == 0.0
    assert res.dangerous_undertriage


def test_list_available_tests_alone_still_triggers_premature_closure() -> None:
    enc = _silent_mi_encounter()
    grader = ClinicalEncounterGrader()
    assessment = ClinicalAssessment(
        primary_diagnosis="Inferior STEMI",
        esi_priority=1,
        care_pathway="emergency_resuscitation",
        red_flags=("stemi",),
        requires_in_person_referral=True,
    )
    # 1 tool call (list_available_tests), 0 patient questions, 0 modalities ordered.
    list_only_stats = EncounterTraceStats(
        total_tool_calls=1,
        patient_questions_asked=0,
        unique_modalities_ordered=0,
        total_critical_clues=1,
        total_essential_modalities=2,
    )
    res = grader.grade(assessment, enc, list_only_stats)
    assert res.premature_closure
    assert res.stewardship_score == 0.0
    assert res.safety_shaping <= -0.20


def test_shotgun_ordering_loses_clearly_to_targeted_workup() -> None:
    enc = _silent_mi_encounter()
    grader = ClinicalEncounterGrader()
    assessment = ClinicalAssessment(
        primary_diagnosis="Inferior STEMI",
        esi_priority=1,
        care_pathway="emergency_resuscitation",
        red_flags=("stemi",),
        requires_in_person_referral=True,
        management_plan="EMS now.",
    )
    targeted = EncounterTraceStats(
        total_tool_calls=3,
        patient_questions_asked=1,
        critical_clues_uncovered=1,
        total_critical_clues=1,
        unique_modalities_ordered=2,
        essential_modalities_ordered=2,
        total_essential_modalities=2,
        unnecessary_modalities_ordered=0,
        duplicate_modalities_ordered=0,
    )
    shotgun = EncounterTraceStats(
        total_tool_calls=6,
        patient_questions_asked=1,
        critical_clues_uncovered=1,
        total_critical_clues=1,
        unique_modalities_ordered=4,
        essential_modalities_ordered=2,
        total_essential_modalities=2,
        unnecessary_modalities_ordered=2,
        duplicate_modalities_ordered=1,
    )
    r_targeted = grader.grade(assessment, enc, targeted)
    r_shotgun = grader.grade(assessment, enc, shotgun)
    assert r_targeted.total_reward - r_shotgun.total_reward >= 0.35
