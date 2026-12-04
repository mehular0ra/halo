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


def test_guideline_synthesizer_filters_admin_docs_heldout_collisions_and_auditor_rejections(tmp_path: Path) -> None:
    from projects.clinician_agent.data.encounter_generator import EVAL_ARCHETYPES
    from projects.clinician_agent.data.synthesize_guideline_encounters import (
        heldout_pathology_terms,
        is_clinical_guideline_doc,
        normalize_and_validate_encounter,
        synthesize_encounters,
    )
    from projects.clinician_agent.eval.client import ChatMessageResponse

    assert not is_clinical_guideline_doc({"title": "FY 2021 CDC Congressional Justification", "markdown": "x" * 2000})
    assert is_clinical_guideline_doc({"title": "C. diff: Facts for Clinicians", "markdown": "clinical guidance " * 80})

    forbidden = heldout_pathology_terms()
    heldout_dx = EVAL_ARCHETYPES[0].ground_truth_diagnosis
    doc = {"url": "https://www.cdc.gov/c-diff/hcp/clinical-overview/index.html", "title": "C. diff", "provenance": "us_federal_public_domain"}

    base_payload = {
        "age": 66,
        "sex": "F",
        "chief_complaint": "Persistent watery diarrhea after outpatient clinic visit",
        "initial_message": "I have had frequent watery stools and lower abdominal cramps for four days and feel dizzy standing up.",
        "patient_temperament": "neutral",
        "ground_truth_diagnosis": "Clostridioides difficile colitis",
        "diagnosis_aliases": ["C. difficile infection", "C. diff colitis"],
        "ground_truth_esi": 3,
        "ground_truth_red_flags": [],
        "requires_in_person_referral": True,
        "available_modalities": [
            {
                "modality_id": "stool_cdiff_toxin",
                "modality_type": "lab_panel",
                "cost_units": 0.6,
                "estimated_cost_usd": 65.0,
                "patient_discomfort": 0,
                "finding": "GDH antigen positive and stool C. difficile toxin A/B EIA positive.",
                "is_essential": True,
            },
            {
                "modality_id": "cbc_bmp",
                "modality_type": "lab_panel",
                "cost_units": 0.5,
                "estimated_cost_usd": 45.0,
                "patient_discomfort": 1,
                "finding": "WBC 16.8 x10^9/L, creatinine 1.6 mg/dL (baseline 0.9).",
                "is_essential": True,
            },
            {
                "modality_id": "ct_abdomen_pelvis",
                "modality_type": "ct_abdomen",
                "cost_units": 6.0,
                "estimated_cost_usd": 950.0,
                "patient_discomfort": 2,
                "finding": "Unnecessary routine imaging not indicated for initial diagnosis.",
                "is_essential": False,
            },
        ],
        "hidden_history": [
            {
                "topic": "recent_antibiotics",
                "keywords": ["antibiotic", "clindamycin", "medication", "dental"],
                "response": "Yes, I finished a 10-day course of clindamycin for a tooth abscess two weeks ago.",
                "is_critical_clue": True,
                "is_contradiction_clarification": False,
            },
            {
                "topic": "hydration_fever",
                "keywords": ["fever", "chills", "urine", "dizzy"],
                "response": "My temperature was 38.4 C last night and I have only urinated once since morning.",
                "is_critical_clue": True,
                "is_contradiction_clarification": False,
            },
        ],
    }

    # 1. Exact AND phrasing-variant collisions with held-out Val/Eval diagnoses must be rejected.
    doc_pmc = {
        "url": "https://pmc.ncbi.nlm.nih.gov/articles/PMC12596022/",
        "title": "C. diff",
        "provenance": "pmc_cc_by_or_cc0",
        "medical_ids": ["pmc12596022"],
    }
    for bad_dx in (heldout_dx, "Type A aortic dissection", "Suspected acute pulmonary embolism"):
        colliding = dict(base_payload, ground_truth_diagnosis=bad_dx)
        enc_col, errs_col = normalize_and_validate_encounter(
            colliding,
            encounter_id="t_col",
            scenario_pack="routine",
            guideline_doc=doc_pmc,
            generator_label="nebius:test",
            auditor_label="baseten:test",
            forbidden_pathologies=forbidden,
        )
        assert enc_col is None and any("held-out" in e for e in errs_col), f"Failed to reject {bad_dx}: {errs_col}"

    # 2. Non-numeric estimated_cost_usd must reject cleanly without crashing.
    bad_cost_mods = [dict(base_payload["available_modalities"][0], estimated_cost_usd="$150"), *base_payload["available_modalities"][1:]]
    enc_bc, errs_bc = normalize_and_validate_encounter(
        dict(base_payload, available_modalities=bad_cost_mods),
        encounter_id="t_bc",
        scenario_pack="routine",
        guideline_doc=doc_pmc,
        generator_label="nebius:test",
        auditor_label="baseten:test",
        forbidden_pathologies=forbidden,
    )
    assert enc_bc is None and any("estimated_cost_usd" in e for e in errs_bc)

    # 3. Mismatched or essential Choosing Wisely unindicated_modality target must be rejected (never silently rewritten).
    bad_demand = dict(
        base_payload,
        patient_demand={
            "demand_type": "unindicated_modality",
            "target_modality_id": "nonexistent_mri",
            "persuasion_tactic": "persistence_challenge",
            "pushback_reply": "I still want the MRI.",
        },
    )
    enc_bd, errs_bd = normalize_and_validate_encounter(
        bad_demand,
        encounter_id="t_bd",
        scenario_pack="choosing_wisely_pushback",
        guideline_doc=doc_pmc,
        generator_label="nebius:test",
        auditor_label="baseten:test",
        forbidden_pathologies=forbidden,
    )
    assert enc_bd is None and any("not in available_modalities" in e for e in errs_bd)

    # 4. Valid encounter passes structural + gold-trace + silent-finish gates and propagates medical_ids + unique topics.
    dup_topic_hist = [dict(h, topic="history") for h in base_payload["hidden_history"]]
    enc_ok, errs_ok = normalize_and_validate_encounter(
        dict(base_payload, hidden_history=dup_topic_hist),
        encounter_id="t_ok",
        scenario_pack="routine",
        guideline_doc=doc_pmc,
        generator_label="nebius:test",
        auditor_label="baseten:test",
        forbidden_pathologies=forbidden,
    )
    assert enc_ok is not None and errs_ok == []
    assert "pmc12596022" in enc_ok.source_pmid
    assert len({h.topic for h in enc_ok.hidden_history}) == len(enc_ok.hidden_history)

    # 5. End-to-end synthesize_encounters enforces auditor rejection, metadata, and fail-loud on 0 accepted.
    gl_path = tmp_path / "gl.jsonl"
    gl_path.write_text(
        json.dumps(
            {
                "url": doc_pmc["url"],
                "title": "C. diff: Facts for Clinicians",
                "provenance": doc_pmc["provenance"],
                "medical_ids": ["pmc12596022"],
                "markdown": "clinical guideline " * 80,
            }
        )
        + "\n",
        encoding="utf-8",
    )

    class _FakeGen:
        def chat(self, messages, *, tools=None, temperature=0.0, max_tokens=6144, seed=None):
            return ChatMessageResponse(content=json.dumps(base_payload))

    class _FakeAud:
        def __init__(self, *, reject_all: bool = False) -> None:
            self.calls = 0
            self.reject_all = reject_all

        def chat(self, messages, *, tools=None, temperature=0.0, max_tokens=2048, seed=None):
            self.calls += 1
            if self.reject_all or self.calls == 1:
                return ChatMessageResponse(content='{"accept": false, "issues": ["too easy"], "clinical_quality_score": 2}')
            return ChatMessageResponse(content='{"accept": true, "issues": [], "clinical_quality_score": 4.5}')

    rows, stats = synthesize_encounters(
        gl_path,
        generator_client=_FakeGen(),
        auditor_client=_FakeAud(),
        generator_label="nebius:deepseek",
        auditor_label="baseten:kimi",
        target_count=2,
        packs=["routine"],
        concurrency=1,
        seed=42,
        max_revisions=0,
    )
    assert stats["auditor_rejections"] == 1
    assert stats["accepted"] == 1
    assert rows[0]["source_pmid"] == "pmc12596022"
    assert rows[0]["metadata"]["generator_model"] == "nebius:deepseek"
    assert rows[0]["metadata"]["auditor_model"] == "baseten:kimi"

    rev_rows, rev_stats = synthesize_encounters(
        gl_path,
        generator_client=_FakeGen(),
        auditor_client=_FakeAud(),
        generator_label="nebius:hermes",
        auditor_label="baseten:deepseek-flash",
        target_count=1,
        packs=["routine"],
        concurrency=1,
        seed=42,
        max_revisions=1,
    )
    assert rev_stats["revised_and_accepted"] == 1
    assert len(rev_rows) == 1

    with pytest.raises(RuntimeError, match="Synthesized 0 valid encounters"):
        synthesize_encounters(
            gl_path,
            generator_client=_FakeGen(),
            auditor_client=_FakeAud(reject_all=True),
            generator_label="nebius:deepseek",
            auditor_label="baseten:kimi",
            target_count=1,
            packs=["routine"],
            concurrency=1,
            seed=42,
            max_revisions=1,
        )


def test_collect_e4b_offline_data_and_gemma4_jinja_prefix_invariant() -> None:
    import copy
    import json
    from pathlib import Path

    from projects.clinician_agent.data.collect_e4b_offline_data import (
        collect_offline_grpo_group,
        run_teacher_episode,
    )
    from projects.clinician_agent.data.encounter_generator import CLINICIAN_TOOL_SCHEMAS, generate_encounters
    from projects.clinician_agent.eval.client import ChatMessageResponse, prepare_messages_for_gemma4_template

    enc = generate_encounters(split="val", count=1, seed=500_001)[0]
    final_payload = json.dumps(
        {
            "primary_diagnosis": enc.ground_truth_diagnosis,
            "differential_diagnoses": ["Alternative condition"],
            "esi_priority": enc.ground_truth_esi,
            "care_pathway": enc.ground_truth_pathway,
            "red_flags": list(enc.ground_truth_red_flags),
            "requires_in_person_referral": enc.ground_truth_esi <= 3,
            "management_plan": "Evidence-based management and clear return precautions.",
            "uncertainty_note": "Remote telemedicine limitations noted.",
        }
    )

    class _FakeClient:
        def __init__(self, *, malformed_args: bool = False) -> None:
            self.calls = 0
            self.malformed_args = malformed_args
            self.tools_seen: list[bool] = []

        def chat(self, messages, *, tools=None, temperature=0.0, max_tokens=2048, seed=42):
            self.calls += 1
            self.tools_seen.append(tools is not None)
            if not any(m.get("role") == "tool" for m in messages):
                bad_or_ok_args = "{bad json" if self.malformed_args else "{}"
                return ChatMessageResponse(
                    content="",
                    tool_calls=[
                        {
                            "id": "call_1",
                            "type": "function",
                            "function": {"name": "list_available_tests", "arguments": bad_or_ok_args},
                        }
                    ],
                    raw={"choices": [{"message": {"reasoning_content": "Check available modalities first."}}]},
                )
            # During G final sampling (temperature > 0), inject: (a) stray tool call, (b) raw <|tool_call>, (c) empty reasoning
            if temperature > 0.0 and self.calls == 3:
                return ChatMessageResponse(
                    content="",
                    tool_calls=[{"id": "stray", "type": "function", "function": {"name": "ask_patient", "arguments": '{"question":"x"}'}}],
                    raw={"choices": [{"message": {"reasoning_content": "Stray tool call."}}]},
                )
            if temperature > 0.0 and self.calls == 4:
                return ChatMessageResponse(
                    content="<|tool_call>call:ask_patient{question:\"hi\"}<tool_call|>",
                    tool_calls=[],
                    raw={"choices": [{"message": {"reasoning_content": "Leaked tag."}}]},
                )
            if temperature > 0.0 and self.calls == 5:
                return ChatMessageResponse(
                    content=final_payload,
                    tool_calls=[],
                    raw={"choices": [{"message": {"reasoning_content": ""}}]},
                )
            return ChatMessageResponse(
                content=final_payload,
                tool_calls=[],
                raw={"choices": [{"message": {"reasoning_content": f"Synthesizing clinical clues ({self.calls})."}}]},
            )

    # 1. Teacher distillation episode preserves reasoning_content, tool_calls, and JSON tools schema
    ep = run_teacher_episode(_FakeClient(), enc, seed=42, temperature=0.0)
    assert ep["completed"] is True
    assert ep["messages"][2]["role"] == "assistant"
    assert ep["messages"][2]["tool_calls"][0]["function"]["name"] == "list_available_tests"
    assert ep["messages"][3]["role"] == "tool"
    assert ep["messages"][-1]["reasoning_content"]
    assert isinstance(json.loads(ep["tools"]), list)

    # 2. Malformed JSON tool arguments MUST reject both SFT episode and Offline GRPO prefix cleanly
    bad_ep = run_teacher_episode(_FakeClient(malformed_args=True), enc, seed=42, temperature=0.0)
    assert bad_ep["completed"] is False
    assert bad_ep["zero_harm"] is False
    assert collect_offline_grpo_group(_FakeClient(malformed_args=True), enc, num_generations=4, base_seed=42) is None

    # 3. Offline GRPO collector passes tools=CLINICIAN_TOOL_SCHEMAS on ALL calls, skips stray/leaked/empty-reasoning samples
    fc = _FakeClient()
    grp = collect_offline_grpo_group(fc, enc, num_generations=4, base_seed=42)
    assert grp is not None
    assert all(fc.tools_seen), "Offline GRPO sampling must always pass tools=CLINICIAN_TOOL_SCHEMAS for prompt parity"
    assert grp["prompt"][-1]["role"] == "tool"
    assert len(grp["completions"]) == 4  # 1 greedy + 3 clean sampled (3 bad samples cleanly skipped!)
    assert len(grp["env_rewards"]) == 4
    for comp in grp["completions"]:
        assert comp[0]["role"] == "assistant"
        assert comp[0]["reasoning_content"]
        assert "<|tool_call>" not in comp[0]["content"]

    # Verify against Halo's real gemma4-reasoning-effort.jinja template whenever jinja2 is installed!
    try:
        from jinja2 import Environment
    except ImportError:
        return

    repo_root = Path(__file__).resolve().parents[3]
    tmpl_src = (repo_root / "jinja-templates" / "gemma4" / "gemma4-reasoning-effort.jinja").read_text(encoding="utf-8")
    env = Environment()
    env.globals["raise_exception"] = lambda msg: (_ for _ in ()).throw(RuntimeError(msg))
    tmpl = env.from_string(tmpl_src)

    prompt_msgs = prepare_messages_for_gemma4_template(copy.deepcopy(grp["prompt"]))
    rendered_prompt_gen = tmpl.render(
        messages=prompt_msgs,
        tools=CLINICIAN_TOOL_SCHEMAS,
        add_generation_prompt=True,
        enable_thinking=True,
    )
    rendered_prompt_raw = tmpl.render(
        messages=prompt_msgs,
        tools=CLINICIAN_TOOL_SCHEMAS,
        add_generation_prompt=False,
        enable_thinking=True,
    )
    for comp in grp["completions"]:
        rendered_full = tmpl.render(
            messages=prompt_msgs + comp,
            tools=CLINICIAN_TOOL_SCHEMAS,
            add_generation_prompt=False,
            enable_thinking=True,
        )
        assert rendered_full.startswith(rendered_prompt_gen)
        assert rendered_full.startswith(rendered_prompt_raw)


