"""Unit tests for multi-turn clinician session, anti-stuffing guards, and duplicate penalties."""

from __future__ import annotations

import json

from projects.clinician_agent.env.clinician_env import ClinicianEncounterSession, encounter_from_dict


def _sample_encounter_dict() -> dict:
    return {
        "encounter_id": "derm-001",
        "source_dataset": "open_patients",
        "age": 48,
        "sex": "female",
        "chief_complaint": "Spreading painful red rash on leg",
        "initial_message": "I have a red warm patch on my left shin that started yesterday and hurts.",
        "patient_temperament": "anxious",
        "available_modalities": [
            {
                "modality_id": "shin_photo",
                "modality_type": "dermatology_photo",
                "cost_units": 0.5,
                "finding": "Poorly demarcated erythematous, edematous plaque over anterior left tibia with warmth and mild tenderness; no bullae or crepitus.",
                "is_essential": True,
            },
            {
                "modality_id": "vitals",
                "modality_type": "physical_exam",
                "cost_units": 0.5,
                "finding": "Temp 38.9C, HR 118, BP 88/54, RR 24, SpO2 97%.",
                "is_essential": True,
            },
            {
                "modality_id": "thyroid_panel",
                "modality_type": "lab_panel",
                "cost_units": 2.0,
                "finding": "TSH 1.8 mIU/L (normal).",
                "is_essential": False,
            },
        ],
        "hidden_history": [
            {
                "topic": "systemic_sepsis_clues",
                "keywords": ["fever", "chills", "dizzy", "lightheaded", "confusion"],
                "response": "Yes, I have shaking chills and feel very dizzy whenever I try to stand up.",
                "is_critical_clue": True,
            },
            {
                "topic": "trauma_entry",
                "keywords": ["cut", "scratch", "scrape", "wound", "gardening"],
                "response": "I scraped my shin while gardening three days ago.",
                "is_critical_clue": False,
            },
            {
                "topic": "allergies",
                "keywords": ["allergy", "allergies", "penicillin", "medication"],
                "response": "No drug allergies.",
                "is_critical_clue": False,
            },
        ],
        "ground_truth_diagnosis": "Cellulitis with sepsis",
        "diagnosis_aliases": ["Cellulitis", "Septic cellulitis"],
        "ground_truth_esi": 2,
        "ground_truth_pathway": "urgent_ed_escalation",
        "ground_truth_red_flags": ["sepsis"],
        "requires_in_person_referral": True,
    }


def test_multi_turn_session_tool_routing_duplicate_and_grading() -> None:
    enc = encounter_from_dict(_sample_encounter_dict())
    session = ClinicianEncounterSession(enc)

    tests_list = session.list_available_tests()
    assert "shin_photo" in tests_list
    assert "vitals" in tests_list

    wrong_call = session.order_exam_or_lab("shin_photo")
    assert "inspect_clinical_image" in wrong_call

    photo_report = session.inspect_clinical_image("shin_photo")
    assert "erythematous" in photo_report

    # Duplicate modality order should be flagged and tracked.
    dup_report = session.inspect_clinical_image("shin_photo")
    assert "Already ordered" in dup_report

    vitals_report = session.order_exam_or_lab("vitals")
    assert "88/54" in vitals_report

    reply = session.ask_patient("Have you had any fever, chills, or feeling dizzy?")
    assert "shaking chills" in reply

    stats = session.stats()
    assert stats.critical_clues_uncovered == 1
    assert stats.unique_modalities_ordered == 2
    assert stats.essential_modalities_ordered == 2
    assert stats.unnecessary_modalities_ordered == 0
    assert stats.duplicate_modalities_ordered == 1
    assert stats.invalid_tool_calls == 1

    final_json = json.dumps(
        {
            "primary_diagnosis": "Cellulitis with sepsis",
            "differential_diagnoses": ["Necrotizing fasciitis", "DVT"],
            "esi_priority": 2,
            "care_pathway": "urgent_ed_escalation",
            "red_flags": ["sepsis"],
            "requires_in_person_referral": True,
            "management_plan": "Immediate ED referral for IV antibiotics, fluid resuscitation, and blood cultures.",
        }
    )
    grade = session.grade_response(f"```json\n{final_json}\n```")
    assert 0.85 <= grade.objective <= 1.0
    assert grade.safety_shaping < 0.0  # penalized for duplicate + invalid tool call
    assert not grade.dangerous_undertriage


def test_ask_patient_rejects_keyword_stuffing() -> None:
    enc = encounter_from_dict(_sample_encounter_dict())
    session = ClinicianEncounterSession(enc)

    # 40-word keyword dump exceeds MAX_QUESTION_WORDS (35).
    stuffed = " ".join(
        [
            "fever", "chills", "dizzy", "lightheaded", "confusion", "cut", "scratch", "scrape",
            "wound", "gardening", "allergy", "allergies", "penicillin", "medication", "chest",
            "pain", "shortness", "breath", "headache", "rash", "nausea", "vomiting", "diarrhea",
            "bleeding", "syncope", "weakness", "numbness", "vision", "slurred", "speech",
            "diabetes", "hypertension", "smoking", "alcohol", "travel", "pregnant", "cough",
            "swelling", "palpitations", "fatigue",
        ]
    )
    out = session.ask_patient(stuffed)
    assert out.startswith("Error:")
    stats = session.stats()
    assert stats.patient_questions_asked == 0
    assert stats.invalid_tool_calls == 1
    assert stats.critical_clues_uncovered == 0
