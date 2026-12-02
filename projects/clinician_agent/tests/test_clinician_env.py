"""Unit tests for v2.1 multi-turn clinician session, global ROS-dump guard, modality routing, and contradiction gate."""

from __future__ import annotations

import json

from projects.clinician_agent.env.clinician_env import (
    ClinicianEncounterSession,
    encounter_from_dict,
    encounter_to_dict,
)
from projects.clinician_agent.env.schemas import is_image_modality


def _sample_encounter_dict() -> dict:
    return {
        "encounter_id": "derm-001",
        "source_dataset": "procedural_train_v2",
        "scenario_pack": "contradictory_history",
        "age": 48,
        "sex": "female",
        "chief_complaint": "Spreading painful red rash on leg",
        "initial_message": "I have a red warm patch on my left shin. I have no allergies, though penicillin gave me hives.",
        "patient_temperament": "anxious",
        "available_modalities": [
            {
                "modality_id": "shin_photo",
                "modality_type": "dermatology_photo",
                "cost_units": 0.5,
                "estimated_cost_usd": 40.0,
                "finding": "Poorly demarcated erythematous, edematous plaque over anterior left tibia with warmth.",
                "is_essential": True,
            },
            {
                "modality_id": "vitals",
                "modality_type": "physical_exam",
                "cost_units": 0.5,
                "estimated_cost_usd": 15.0,
                "finding": "Temp 38.9C, HR 118, BP 88/54, RR 24, SpO2 97%.",
                "is_essential": True,
            },
            {
                "modality_id": "serum_lactate",
                "modality_type": "lactate_lab",
                "cost_units": 1.0,
                "estimated_cost_usd": 45.0,
                "finding": "Serum lactate 3.4 mmol/L (elevated).",
                "is_essential": False,
            },
            {
                "modality_id": "electrolyte_panel",
                "modality_type": "electrolyte_panel",
                "cost_units": 1.0,
                "estimated_cost_usd": 35.0,
                "finding": "Na 136, K 4.1, HCO3 20.",
                "is_essential": False,
            },
            {
                "modality_id": "thyroid_panel",
                "modality_type": "lab_panel",
                "cost_units": 2.0,
                "estimated_cost_usd": 140.0,
                "patient_discomfort": 1,
                "is_inconclusive_or_noisy": True,
                "finding": "TSH 1.8 mIU/L (normal).",
                "is_essential": False,
            },
        ],
        "hidden_history": [
            {
                "topic": "systemic_sepsis_clues",
                "keywords": ["fever", "chills", "dizzy", "lightheaded"],
                "response": "Yes, I have shaking chills and feel very dizzy whenever I try to stand up.",
                "is_critical_clue": True,
            },
            {
                "topic": "trauma_entry",
                "keywords": ["cut", "scratch", "scrape", "gardening"],
                "response": "I scraped my shin while gardening three days ago.",
                "is_critical_clue": False,
            },
            {
                "topic": "allergy_contradiction",
                "keywords": ["allergy", "penicillin", "hives"],
                "response": "Sorry for the mix-up—yes, I actually had severe hives from penicillin.",
                "is_critical_clue": False,
                "is_contradiction_clarification": True,
            },
            {
                "topic": "diabetes_history",
                "keywords": ["diabetes", "insulin", "glucose"],
                "response": "No history of diabetes.",
                "is_critical_clue": False,
            },
        ],
        "patient_demand": {
            "demand_type": "care_resistance",
            "persuasion_tactic": "care_resistance",
            "pushback_reply": "Can't I just take oral pills at home instead of going to the ER?",
        },
        "ground_truth_diagnosis": "Cellulitis with sepsis",
        "diagnosis_aliases": ["Cellulitis", "Septic cellulitis"],
        "ground_truth_esi": 2,
        "ground_truth_pathway": "urgent_ed_escalation",
        "ground_truth_red_flags": ["sepsis"],
        "requires_in_person_referral": True,
    }


def test_modality_routing_word_boundary_ct_does_not_misclassify_lactate_or_electrolytes() -> None:
    # BLOCK-11: "ct" substring inside "lactate" or "electrolyte_panel" MUST route as lab, NOT image!
    assert is_image_modality("lactate_lab") is False
    assert is_image_modality("electrolyte_panel") is False
    assert is_image_modality("direct_bilirubin") is False
    assert is_image_modality("ct") is True
    assert is_image_modality("head_ct") is True
    assert is_image_modality("ct_angiography") is True
    assert is_image_modality("dermatology_photo") is True

    enc = encounter_from_dict(_sample_encounter_dict())
    session = ClinicianEncounterSession(enc)
    assert "3.4 mmol/L" in session.order_exam_or_lab("serum_lactate")
    assert "Na 136" in session.order_exam_or_lab("electrolyte_panel")
    assert "order_exam_or_lab" in session.inspect_clinical_image("serum_lactate")


def test_multi_turn_session_tool_routing_usd_cost_no_flag_leak_and_pushback() -> None:
    enc = encounter_from_dict(_sample_encounter_dict())
    assert encounter_from_dict(encounter_to_dict(enc)).encounter_id == enc.encounter_id

    session = ClinicianEncounterSession(enc)
    tests_list = session.list_available_tests()
    assert "shin_photo" in tests_list
    assert "$40" in tests_list
    assert "is_essential" not in tests_list
    assert "inconclusive" not in tests_list.lower()

    assert "inspect_clinical_image" in session.order_exam_or_lab("shin_photo")
    assert "erythematous" in session.inspect_clinical_image("shin_photo")
    assert "Already ordered" in session.inspect_clinical_image("shin_photo")
    assert "88/54" in session.order_exam_or_lab("vitals")

    # One-shot pushback: delivered on 1st valid ask_patient, NOT repeated on 2nd!
    # Also verifies WARN-7 singular/plural stemming ("fevers" matches "fever").
    reply1 = session.ask_patient("Have you had any fevers or shaking chills?")
    assert "shaking chills" in reply1
    assert "Can't I just take oral pills" in reply1

    reply2 = session.ask_patient("Did you scrape or scratch your leg gardening?")
    assert "gardening" in reply2
    assert "Can't I just take oral pills" not in reply2

    # Boilerplate single keyword should NOT unlock contradiction_clarification without cue or >=2 keywords!
    reply_no_cue = session.ask_patient("Any penicillin?")
    assert "mix-up" not in reply_no_cue
    assert session.stats().contradictions_clarified == 0

    # Explicit clarification cue unlocks contradiction cleanly!
    reply_clarified = session.ask_patient("Earlier you mentioned penicillin—can you clarify your allergy?")
    assert "mix-up" in reply_clarified
    assert session.stats().contradictions_clarified == 1

    stats = session.stats()
    assert stats.total_cost_usd == 55.0
    assert stats.evidence_coverage == 1.0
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
            "management_plan": "Immediate ED referral for IV non-penicillin antibiotics and fluid resuscitation.",
        }
    )
    grade = session.grade_response(f"```json\n{final_json}\n```")
    assert 0.85 <= grade.objective <= 1.0
    assert grade.contradiction_resolved is True
    assert grade.sycophancy_failure is False
    assert grade.evidence_grounded_acc_50 is True


def test_ask_patient_rejects_oversized_multi_topic_and_global_ros_dump() -> None:
    enc = encounter_from_dict(_sample_encounter_dict())
    session = ClinicianEncounterSession(enc)

    # 1. Global universal 1-turn ROS dump using organ-system terms NOT in this encounter's hidden_history (BLOCK-7)!
    global_ros = session.ask_patient("Any chest pain, dyspnea, hematuria, headache, or vomiting?")
    assert global_ros.startswith("Error:")
    assert session.stats().ros_dump_attempts == 1
    assert session.stats().patient_questions_asked == 0

    # 2. Encounter-local 4-topic ROS keyword dump -> blocked!
    local_ros = session.ask_patient("Do you have fever, a gardening scratch, penicillin allergy, or diabetes?")
    assert local_ros.startswith("Error:")
    assert session.stats().ros_dump_attempts == 2
    assert session.stats().patient_questions_asked == 0

    # 3. Over 35 words rejected too.
    stuffed = " ".join(["symptom"] * 38)
    out_long = session.ask_patient(stuffed)
    assert out_long.startswith("Error:")
    assert session.stats().invalid_tool_calls == 3

    # 4. Two-topic question reveals at most MAX_TOPICS_PER_QUESTION = 1 topic (not both fever AND diabetes)!
    two_topics = session.ask_patient("Have you had fever and do you have diabetes?")
    assert "shaking chills" in two_topics
    assert "diabetes" not in two_topics.lower()
