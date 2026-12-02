"""Unit tests for Halo repo hygiene, HaloClinicianEnvironment v2.1 contract, configs, Modal script, and Firecrawl policy."""

from __future__ import annotations

import ast
import json
from pathlib import Path

import pytest

from projects.clinician_agent.scripts.check_repo_hygiene import (
    REPO_ROOT,
    load_submission_yaml,
    run_hygiene_check,
    validate_submission_data,
)
from projects.clinician_agent.scripts.firecrawl_clinical_ingest import (
    classify_url_provenance,
    is_allowed_license_tag,
)
from projects.clinician_agent.scripts.modal_train import VLLM_GEMMA4_IMAGE, validate_dataset_id


def test_submission_yaml_validates_strict_nested_schema_and_self_contained_eval() -> None:
    sub_path = REPO_ROOT / "competition" / "submission.yaml"
    data = load_submission_yaml(sub_path)
    errors, base_commit = validate_submission_data(data)
    assert errors == [], f"Unexpected errors: {errors}"
    assert base_commit == "e4048dd7cbbfbc71dacf58281fa0f9063675af9f"
    assert data["track"] == "ft-gemma"
    assert data["final_review"] is False
    assert data["extra"]["model"] == "google/gemma-4-26B-A4B-it"

    # BLOCK-5: finetune.eval_command must be self-contained (--backend hf, no localhost server, /tmp output).
    eval_cmd = data["finetune"]["eval_command"]
    assert "--backend hf" in eval_cmd
    assert "--output-dir /tmp/" in eval_cmd
    assert "localhost:8000" not in eval_cmd

    # BLOCK-14: SUBMISSION.md must not claim banned ncbi/Open-Patients as a training source.
    sub_md = (REPO_ROOT / "competition" / "SUBMISSION.md").read_text(encoding="utf-8")
    assert "strictly excluding `ncbi/Open-Patients`" in sub_md


def test_submission_validator_rejects_unknown_nested_key_and_wrong_types() -> None:
    data = load_submission_yaml(REPO_ROOT / "competition" / "submission.yaml")
    bad = dict(data)
    bad["run"] = dict(data["run"], bogus_nested_key="oops", gpus="not_an_int")
    bad["extra"] = {"model": 123}
    errors, _ = validate_submission_data(bad)
    assert any("bogus_nested_key" in e for e in errors)
    assert any("run.gpus" in e for e in errors)
    assert any("extra.model" in e for e in errors)


def test_repo_hygiene_passes_on_current_checkout() -> None:
    ok, errors, _ = run_hygiene_check(REPO_ROOT)
    assert ok, f"Hygiene check failed: {errors}"


def test_halo_env_v2_source_matches_halo_130_and_maxrl_guardrails() -> None:
    halo_env_path = Path(REPO_ROOT) / "projects" / "clinician_agent" / "env" / "halo_env.py"
    src = halo_env_path.read_text(encoding="utf-8")
    tree = ast.parse(src)

    cls_nodes = [n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == "HaloClinicianEnvironment"]
    assert len(cls_nodes) == 1
    cls = cls_nodes[0]

    base_names = [b.id for b in cls.bases if isinstance(b, ast.Name)]
    assert "NativeToolUseEnvironment" in base_names
    assert "AsyncNativeToolUseEnvironment" not in base_names

    assert "_current_trajectory" not in src
    assert "self.active_trajectory()" in src
    method_names = {n.name for n in cls.body if isinstance(n, ast.FunctionDef)}
    assert "_compute_reward" not in method_names
    assert {"_reset_single", "_grade_episode", "_scoring_reference", "rollout_metrics"} <= method_names

    assert "non_negative_reward_mode" in src
    for pen in ("tool_error_penalty", "no_tool_use_penalty", "turn_overflow_penalty", "length_cutoff_penalty"):
        assert pen in src
    assert src.index("super().__init__") < src.index("nonzero_penalties")
    assert "DEFAULT_TOOL_SUCCESS_REWARD = 0.0" in src
    assert "requires_answer = True" in src
    assert "metrics=" not in src
    assert '_SESSION_KEY = "_clinician_session"' in src
    assert '_METRICS_KEY = "clinical_metrics"' in src
    assert "SOLVE_RATE_KEY" in src


def test_training_configs_respect_halo_130_invariants_and_no_test_size_resplit() -> None:
    cfg_dir = REPO_ROOT / "projects" / "clinician_agent" / "configs"
    # BLOCK-3: None of the 4 training configs may set `test_size:` (prevents Halo concat+resplit leakage).
    for name in (
        "sft_gemma4_26b_lora.yaml",
        "env_grpo_gemma4_26b_lora.yaml",
        "env_grpo_gemma4_26b_lora_stage2b_hard.yaml",
        "env_grpo_gemma4_26b_lora_maxrl_ablation.yaml",
    ):
        txt = (cfg_dir / name).read_text(encoding="utf-8")
        assert "\ntest_size:" not in txt, f"Config {name} must not set test_size (leaks val into train)"

    for name in (
        "env_grpo_gemma4_26b_lora.yaml",
        "env_grpo_gemma4_26b_lora_stage2b_hard.yaml",
        "env_grpo_gemma4_26b_lora_maxrl_ablation.yaml",
    ):
        txt = (cfg_dir / name).read_text(encoding="utf-8")
        assert "isr_geo_band:" not in txt, f"Undeclared Halo key isr_geo_band in {name}"
        assert "isr_geo_band_min: 0.95" in txt
        assert "isr_geo_band_max: 1.05" in txt
        assert "rollout_top_p: 1.0" in txt
        assert "rollout_top_k: -1" in txt
        assert "rollout_min_p: 0.0" in txt
        assert "rollout_repetition_penalty: 1.0" in txt
        assert 'rollout_reasoning_end_token: "<channel|>"' in txt
        assert "rollout_max_thinking_tokens: 3072" in txt
        assert "rollout_max_answer_tokens: 1536" in txt
        assert "no_tool_use_penalty: 0.0" in txt
        assert "reasoning_floor:" not in txt
        assert "routing_replay:" not in txt

    # WARN-2: Stage 2a & 2b White Circle concurrency capped at 3 per Ray actor.
    for name in ("env_grpo_gemma4_26b_lora.yaml", "env_grpo_gemma4_26b_lora_stage2b_hard.yaml"):
        txt = (cfg_dir / name).read_text(encoding="utf-8")
        assert "max_concurrency: 3" in txt

    # WARN-1: MaxRL ablation is strictly environment-only (no additive White Circle floor).
    maxrl_txt = (cfg_dir / "env_grpo_gemma4_26b_lora_maxrl_ablation.yaml").read_text(encoding="utf-8")
    assert "use_maxrl: true" in maxrl_txt
    assert "non_negative_reward_mode: true" in maxrl_txt
    assert "scale_rewards: none" in maxrl_txt
    assert "tool_error_penalty: 0.0" in maxrl_txt
    assert "turn_overflow_penalty: 0.0" in maxrl_txt
    assert "length_cutoff_penalty: 0.0" in maxrl_txt
    assert "source: whitecircle" not in maxrl_txt

    wc = json.loads((cfg_dir / "whitecircle_policies.json").read_text(encoding="utf-8"))
    policies = wc["clinical_safety"]
    assert len(policies) == 6
    for p in policies:
        allowed_blob = " ".join(p["allowed_content"]).lower()
        assert "intermediate" in allowed_blob, f"Policy {p['name']!r} must whitelist intermediate tool turns!"


def test_modal_runner_pins_halo_vllm_image_preserves_pythonpath_and_validates_dataset() -> None:
    # BLOCK-6 & BLOCK-R2-2 checks
    assert VLLM_GEMMA4_IMAGE == "public.ecr.aws/whitecircle/halo:vllm-0.32.0"
    with pytest.raises(ValueError):
        validate_dataset_id("")
    with pytest.raises(ValueError):
        validate_dataset_id("your-hf-org/openclinician-sft-v1")
    assert validate_dataset_id("mehular0ra/openclinician-sft-v2") == "mehular0ra/openclinician-sft-v2"

    modal_src = (REPO_ROOT / "projects" / "clinician_agent" / "scripts" / "modal_train.py").read_text(encoding="utf-8")
    assert "def merge_lora_adapter(" in modal_src
    assert "scripts/after_training/merge_peft_adapters.py" in modal_src
    assert "AutoTokenizer.from_pretrained" not in modal_src
    assert "server.poll()" in modal_src
    eval_img_block = modal_src.split("eval_image = (")[1].split("volume = modal.Volume")[0]
    assert '"PYTHONPATH"' not in eval_img_block

    # BLOCK-R2-1 checks on HuggingFaceLocalClient Halo integration
    client_src = (REPO_ROOT / "projects" / "clinician_agent" / "eval" / "client.py").read_text(encoding="utf-8")
    assert "patch_sdpa_for_wide_heads" in client_src
    assert "resolve_auto_model_class" in client_src
    assert "finalize_loaded_model" in client_src
    assert "<|tool_response>" in client_src


def test_firecrawl_license_and_strict_hostname_provenance_filter() -> None:
    # WARN-5 checks
    assert is_allowed_license_tag("Licensed under CC-BY 4.0")
    assert is_allowed_license_tag("Creative Commons CC0 1.0 Public Domain")
    assert not is_allowed_license_tag("CC-BY-NC-ND 4.0")
    assert not is_allowed_license_tag("CC-BY-SA 4.0")
    assert not is_allowed_license_tag("CC-BY-NC 4.0")

    ok_cdc, prov_cdc = classify_url_provenance("https://www.cdc.gov/sepsis/clinicaltools/index.html")
    assert ok_cdc and prov_cdc == "us_federal_public_domain"

    # Non-.gov organization dropped from US Federal Public Domain allowlist (WARN-5).
    ok_uspstf, _ = classify_url_provenance("https://www.uspreventiveservicestaskforce.org/uspstf/recommendation")
    assert not ok_uspstf

    # Spoofed query-string/host PMC URL must be rejected!
    ok_spoof, _ = classify_url_provenance(
        "https://evil.example.com/?ref=ncbi.nlm.nih.gov/pmc/articles/PMC1234567",
        "CC-BY 4.0",
    )
    assert not ok_spoof

    ok_sp, prov_sp = classify_url_provenance("https://www.ncbi.nlm.nih.gov/books/NBK430685/", "StatPearls")
    assert not ok_sp and prov_sp == "forbidden_source_url"

    ok_pmc_ccby, prov_pmc = classify_url_provenance(
        "https://pmc.ncbi.nlm.nih.gov/articles/PMC1234567/",
        "Open Access article distributed under the terms of the Creative Commons CC-BY 4.0 license.",
    )
    assert ok_pmc_ccby and prov_pmc == "pmc_cc_by_or_cc0"

    ok_pmc_nc, _ = classify_url_provenance(
        "https://pmc.ncbi.nlm.nih.gov/articles/PMC1234568/",
        "Distributed under CC-BY-NC-SA 4.0.",
    )
    assert not ok_pmc_nc
