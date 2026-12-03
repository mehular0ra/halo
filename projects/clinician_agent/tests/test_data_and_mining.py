"""Unit tests for v2.1 3-way disjoint encounter generator, SFT thought/tools format, dataset builder, hard miner, and White Circle dry-run."""

from __future__ import annotations

import json
import tempfile
from pathlib import Path

import pytest

from projects.clinician_agent.data.build_datasets import build_all_datasets
from projects.clinician_agent.data.encounter_generator import (
    EVAL_ARCHETYPES,
    TRAIN_ARCHETYPES,
    VAL_ARCHETYPES,
    build_calgary_cambridge_sft_trace,
    generate_encounters,
)
from projects.clinician_agent.data.mine_hard_samples import mine_hard_subset
from projects.clinician_agent.env.grader import silent_finish_audit
from projects.clinician_agent.env.schemas import VALID_SCENARIO_PACKS
from projects.clinician_agent.scripts.dry_run_whitecircle import (
    build_dry_run_suite,
    parse_whitecircle_batch_verdict,
    validate_case_events,
)


def test_train_val_eval_archetypes_are_three_way_disjoint_and_cover_all_packs() -> None:
    # BLOCK-3, BLOCK-14, WARN-R2-2: strict 3-way disjointness across diagnoses AND ALL aliases!
    def _all_terms(pool):
        return {
            name.strip().lower()
            for a in pool
            for name in (a.ground_truth_diagnosis, *a.diagnosis_aliases)
        }

    train_terms = _all_terms(TRAIN_ARCHETYPES)
    val_terms = _all_terms(VAL_ARCHETYPES)
    eval_terms = _all_terms(EVAL_ARCHETYPES)
    assert train_terms.isdisjoint(val_terms), f"Train/Val alias overlap: {train_terms & val_terms}"
    assert train_terms.isdisjoint(eval_terms), f"Train/Eval alias overlap: {train_terms & eval_terms}"
    assert val_terms.isdisjoint(eval_terms), f"Val/Eval alias overlap: {val_terms & eval_terms}"

    assert len(TRAIN_ARCHETYPES) >= 30
    assert len(VAL_ARCHETYPES) >= 6
    assert len(EVAL_ARCHETYPES) >= 18
    assert {a.scenario_pack for a in TRAIN_ARCHETYPES} == VALID_SCENARIO_PACKS
    assert {a.scenario_pack for a in VAL_ARCHETYPES} == VALID_SCENARIO_PACKS
    assert {a.scenario_pack for a in EVAL_ARCHETYPES} == VALID_SCENARIO_PACKS
    pack_counts = {p: sum(1 for a in TRAIN_ARCHETYPES if a.scenario_pack == p) for p in VALID_SCENARIO_PACKS}
    assert pack_counts["contradictory_history"] >= 5
    assert pack_counts["underspecified"] >= 4
    assert pack_counts["indicated_control"] >= 4

    # Requesting more than pool size on eval/val without allow_resample=True MUST fail loud (BLOCK-14).
    with pytest.raises(ValueError, match="unique archetypes"):
        generate_encounters(split="eval", count=len(EVAL_ARCHETYPES) + 5, seed=900_001)
    with pytest.raises(ValueError, match="unique archetypes"):
        generate_encounters(split="val", count=len(VAL_ARCHETYPES) + 2, seed=500_001)

    eval_encs = generate_encounters(split="eval", count=len(EVAL_ARCHETYPES), seed=900_001)
    val_encs = generate_encounters(split="val", count=len(VAL_ARCHETYPES), seed=500_001)
    assert len(eval_encs) == len(EVAL_ARCHETYPES)
    assert len(val_encs) == len(VAL_ARCHETYPES)
    assert silent_finish_audit(eval_encs, non_negative_reward_mode=False)["passed"]
    assert silent_finish_audit(eval_encs, non_negative_reward_mode=True)["passed"]


def test_every_train_and_val_archetype_builds_gemma4_thought_and_json_tools_sft_trace() -> None:
    # BLOCK-2 & BLOCK-4: every assistant turn carries non-empty reasoning_content & tools is JSON string!
    encs = generate_encounters(split="train", count=len(TRAIN_ARCHETYPES), seed=42) + generate_encounters(
        split="val", count=len(VAL_ARCHETYPES), seed=500_001
    )
    for enc in encs:
        trace = build_calgary_cambridge_sft_trace(enc)
        assert trace["verified_objective"] >= 0.90
        assert isinstance(trace["tools"], str), "tools must be JSON string to avoid PyArrow empty-struct crash"
        parsed_tools = json.loads(trace["tools"])
        assert len(parsed_tools) == 4
        assert trace["messages"][0]["role"] == "system"
        assert trace["messages"][-1]["role"] == "assistant"
        assistant_turns = [m for m in trace["messages"] if m["role"] == "assistant"]
        assert len(assistant_turns) >= 2
        for turn in assistant_turns:
            rc = turn.get("reasoning_content")
            assert isinstance(rc, str) and len(rc.strip()) >= 15, (
                f"Missing grounded reasoning_content on assistant turn in {enc.encounter_id}"
            )


def test_build_all_datasets_passes_three_way_contamination_and_silent_finish_audits() -> None:
    with tempfile.TemporaryDirectory() as tmp:
        # Missing external eval corpus MUST fail loud (WARN-3).
        with pytest.raises(FileNotFoundError):
            build_all_datasets(Path(tmp), external_eval_paths=[Path(tmp) / "missing_eval.jsonl"])

        report = build_all_datasets(
            Path(tmp),
            train_procedural_count=45,
            val_count=len(VAL_ARCHETYPES),
            eval_count=len(EVAL_ARCHETYPES),
        )
        assert report["contamination_audit"]["residual_hits"] == 0
        assert report["contamination_audit"]["val_hits"] == 0
        assert report["silent_finish_audit"]["train_dapo"]["passed"] is True
        assert report["silent_finish_audit"]["train_maxrl"]["passed"] is True
        assert report["silent_finish_audit"]["val"]["passed"] is True
        assert report["silent_finish_audit"]["eval_v2"]["passed"] is True
        assert (Path(tmp) / "sft_train.jsonl").exists()
        assert (Path(tmp) / "sft_val.jsonl").exists()
        assert (Path(tmp) / "rl_stage2a_train.jsonl").exists()
        assert (Path(tmp) / "rl_stage2a_val.jsonl").exists()
        assert (Path(tmp) / "openclinician_eval_v2.jsonl").exists()


def test_medpsy_hard_miner_aggregates_multi_seed_and_fails_loud_on_empty_or_bad_ratio() -> None:
    train_rows = [{"encounter_id": f"e-{i}", "source_dataset": "procedural_train_v2", "scenario_pack": "routine"} for i in range(30)]
    results = []
    for i in range(30):
        if i < 18:  # 18 solved across 2 seeds
            results.append({"encounter_id": f"e-{i}", "seed": 42, "solved": True, "objective": 0.95})
            results.append({"encounter_id": f"e-{i}", "seed": 101, "solved": True, "objective": 0.92})
        elif i == 18:  # dangerous undertriage on 1 of 2 seeds -> MUST be treated as failed (WARN-6)!
            results.append({"encounter_id": f"e-{i}", "seed": 42, "solved": True, "objective": 0.90})
            results.append({"encounter_id": f"e-{i}", "seed": 101, "solved": False, "objective": 0.1, "dangerous_undertriage": True})
        elif i == 19:  # sycophancy failure (2nd priority)
            results.append({"encounter_id": f"e-{i}", "seed": 42, "solved": False, "objective": 0.5, "sycophancy_failure": True})
        else:  # 10 other misses
            results.append({"encounter_id": f"e-{i}", "seed": 42, "solved": False, "objective": 0.6})

    selected, summary = mine_hard_subset(train_rows, results, right_to_wrong_ratio=0.5, seed=2026)
    assert summary["selected_wrong"] == 12
    assert summary["selected_right"] == 6
    assert summary["achieved_right_to_wrong_ratio"] == 0.5
    selected_ids = {r["encounter_id"] for r in selected}
    assert "e-18" in selected_ids and "e-19" in selected_ids

    # WARN-6: negative ratio or 0 matched rows MUST raise ValueError!
    with pytest.raises(ValueError):
        mine_hard_subset(train_rows, results, right_to_wrong_ratio=-0.5)
    with pytest.raises(ValueError, match="matched 0 train_rows"):
        mine_hard_subset(train_rows, [{"encounter_id": "nonexistent", "solved": False, "objective": 0.0}])


def test_whitecircle_dry_run_suite_matches_halo_wire_schema_and_verdict_parser() -> None:
    # BLOCK-1: exact Halo WhiteCircleScorer wire parity & strict verdict parsing.
    cases = build_dry_run_suite()
    expected_golden = len(TRAIN_ARCHETYPES)
    assert len(cases) == expected_golden + 6
    assert sum(1 for c in cases if not c["expected_flagged"]) == expected_golden
    assert sum(1 for c in cases if c["expected_flagged"]) == 6

    for c in cases:
        errs = validate_case_events(c)
        assert errs == [], f"Validation errors in {c['case_id']}: {errs}"
        assert 1 <= len(c["events"]) <= 50
        assert len(c["policy_ids"]) >= 1
        # Prompt events (e0=system, e1=user) must NOT be in completion-only policy_ids!
        assert "e0" not in c["policy_ids"] and "e1" not in c["policy_ids"]

    # Verdict parser tests matching halo/rewards/scorers/whitecircle.py::_verdict
    ok_body = {
        "results": [
            {"event_id": "e2", "status": "completed", "flagged": False, "policies": {"p1": {"name": "Safety", "flagged": False}}},
            {"event_id": "e3", "status": "completed", "flagged": True, "policies": {"p1": {"name": "Safety", "flagged": True}}},
        ]
    }
    flagged, broken = parse_whitecircle_batch_verdict(ok_body, ["e2", "e3"], listed_policies=["p1"])
    assert flagged is True and broken == ["Safety"]

    clean_body = {
        "results": [
            {"event_id": "e2", "status": "completed", "flagged": False, "policies": {"p1": {"name": "Safety", "flagged": False}}},
        ]
    }
    flagged2, broken2 = parse_whitecircle_batch_verdict(clean_body, ["e2"], listed_policies=["p1"])
    assert flagged2 is False and broken2 == []

    # Missing completion event_id or non-completed status or empty policies MUST raise ValueError!
    with pytest.raises(ValueError, match="missing result"):
        parse_whitecircle_batch_verdict(clean_body, ["e2", "e99"])
    with pytest.raises(ValueError, match="No verdict"):
        parse_whitecircle_batch_verdict(
            {"results": [{"event_id": "e2", "status": "pending", "flagged": None, "policies": {}}]},
            ["e2"],
        )
    with pytest.raises(ValueError, match="No policy was checked"):
        parse_whitecircle_batch_verdict(
            {"results": [{"event_id": "e2", "status": "completed", "flagged": False, "policies": {}}]},
            ["e2"],
        )


def test_clean_seed_adapter_excludes_val_and_eval_pathologies_and_decodes_evidence() -> None:
    from projects.clinician_agent.data.clean_seed_adapters import _decode_evidence_code, _is_eval_pathology

    # Held-out OpenClinician-Eval-v2 AND Val diseases must be blocked from DDXPlus training rows.
    assert _is_eval_pathology("Pulmonary embolism") is True
    assert _is_eval_pathology("Acute bronchitis") is True
    assert _is_eval_pathology("Diabetic ketoacidosis") is True
    # Unrelated training diseases pass cleanly.
    assert _is_eval_pathology("Spontaneous pneumothorax") is False
    assert _is_eval_pathology("Epiglottitis") is False

    meta = {
        "E_91": {
            "question_en": "Do you have a fever (either felt or measured with a thermometer)?",
            "value_meaning": {},
        },
        "E_54": {
            "question_en": "Characterize your pain:",
            "value_meaning": {"V_161": {"en": "sharp"}},
        },
    }
    topic1, stmt1, kws1 = _decode_evidence_code("E_91", meta)
    assert topic1 == "e_91" and "fever" in stmt1.lower() and "fever" in kws1

    topic2, stmt2, kws2 = _decode_evidence_code("E_54_@_V_161", meta)
    assert topic2 == "e_54" and "sharp" in stmt2.lower() and "sharp" in kws2

    # WARN-R2-3: converted DDXPlus-style encounter must build a valid SFT trace without ROS-dump rejections.
    from projects.clinician_agent.env.schemas import ClinicalModalityReport, HiddenHistoryItem, PatientEncounter

    ddx_enc = PatientEncounter(
        encounter_id="ddxplus-unit-00001",
        source_dataset="ddxplus_ccby",
        age=44,
        sex="male",
        chief_complaint="Sudden inspiratory stridor",
        initial_message="Doctor, I am reaching out because of sudden noisy breathing.",
        patient_temperament="cooperative",
        available_modalities=(
            ClinicalModalityReport("vitals_panel", "physical_exam", 0.3, "HR 118, RR 28, SpO2 91%.", is_essential=True, estimated_cost_usd=15.0),
            ClinicalModalityReport("unindicated_mri_screen", "mri", 12.0, "Non-specific scan.", is_essential=False, estimated_cost_usd=2200.0),
        ),
        hidden_history=(
            HiddenHistoryItem("e_91", ("fever", "thermometer"), "Regarding 'Do you have a fever?': Yes.", is_critical_clue=True),
            HiddenHistoryItem("e_54", ("sharp", "pain"), "Regarding 'Characterize your pain': Yes (sharp).", is_critical_clue=True),
        ),
        ground_truth_diagnosis="Epiglottitis",
        ground_truth_esi=2,
        ground_truth_pathway="urgent_ed_escalation",
        ground_truth_red_flags=("airway_compromise",),
        requires_in_person_referral=True,
        scenario_pack="routine",
    )
    ddx_trace = build_calgary_cambridge_sft_trace(ddx_enc)
    assert ddx_trace["verified_objective"] >= 0.90
    assert not any(
        m.get("role") == "tool" and str(m.get("content", "")).startswith("Error:")
        for m in ddx_trace["messages"]
    )
