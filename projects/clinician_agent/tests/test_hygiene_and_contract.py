"""Unit tests for Halo repo hygiene, HaloClinicianEnvironment v2.1 contract, configs, Modal script, and Firecrawl policy."""

from __future__ import annotations

import ast
import json
import re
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
from projects.clinician_agent.scripts.modal_train import (
    VLLM_GEMMA4_IMAGE,
    build_merge_command,
    validate_dataset_id,
)


def test_submission_yaml_validates_strict_nested_schema_and_self_contained_eval() -> None:
    sub_path = REPO_ROOT / "competition" / "submission.yaml"
    data = load_submission_yaml(sub_path)
    errors, base_commit = validate_submission_data(data)
    assert errors == [], f"Unexpected errors: {errors}"
    assert base_commit == "e4048dd7cbbfbc71dacf58281fa0f9063675af9f"
    assert data["track"] == "ft-gemma"
    assert isinstance(data["final_review"], bool)
    assert data["final_review"] is True
    assert data["writeup"].startswith("https://")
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
    # BLOCK-3: None of the training configs may set `test_size:` (prevents Halo concat+resplit leakage).
    for name in (
        "sft_gemma4_26b_lora.yaml",
        "sft_gemma4_e4b_lora.yaml",
        "offline_grpo_gemma4_e4b_lora_wc.yaml",
        "env_grpo_gemma4_26b_lora.yaml",
        "env_grpo_gemma4_26b_lora_hfjobs_envonly.yaml",
        "env_grpo_gemma4_26b_lora_stage2b_hard.yaml",
        "env_grpo_gemma4_26b_lora_stage2c_wc.yaml",
        "env_grpo_gemma4_26b_lora_maxrl_ablation.yaml",
    ):
        txt = (cfg_dir / name).read_text(encoding="utf-8")
        assert "\ntest_size:" not in txt, f"Config {name} must not set test_size (leaks val into train)"
        expected_attn = "attn_implementation: eager" if "_e4b_" in name else "attn_implementation: sdpa"
        assert expected_attn in txt, f"Config {name} must specify {expected_attn!r}"
        assert "moe_balancing: none" in txt
        assert "save_only_model: true" in txt

    for name in (
        "env_grpo_gemma4_26b_lora.yaml",
        "env_grpo_gemma4_26b_lora_hfjobs_envonly.yaml",
        "env_grpo_gemma4_26b_lora_stage2b_hard.yaml",
        "env_grpo_gemma4_26b_lora_stage2c_wc.yaml",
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
        assert 'ray_address: "auto"' in txt
        m_budget = re.search(r"(?m)^rollout_actor_budget:\s*(\d+)\b", txt)
        assert m_budget is not None and int(m_budget.group(1)) in (4, 8, 16)
        m_conc_rollouts = re.search(r"(?m)^max_concurrent_rollouts:\s*(\d+)\b", txt)
        m_eval_bs = re.search(r"(?m)^eval_rollout_batch_size:\s*(\d+)\b", txt)
        assert m_conc_rollouts is not None and m_eval_bs is not None
        assert int(m_eval_bs.group(1)) <= int(m_conc_rollouts.group(1)), (
            f"{name}: eval_rollout_batch_size ({m_eval_bs.group(1)}) must be <= max_concurrent_rollouts "
            f"({m_conc_rollouts.group(1)}) per Halo _reject_eval_round_over_cap"
        )
        assert "reasoning_floor:" not in txt
        assert "routing_replay:" not in txt

    # WARN-2: White Circle concurrency capped at <= 3 per Ray actor.
    for name in (
        "env_grpo_gemma4_26b_lora.yaml",
        "env_grpo_gemma4_26b_lora_stage2b_hard.yaml",
        "env_grpo_gemma4_26b_lora_stage2c_wc.yaml",
    ):
        txt = (cfg_dir / name).read_text(encoding="utf-8")
        m_conc = re.search(r"(?m)^\s*max_concurrency:\s*(\d+)\b", txt)
        assert m_conc is not None, f"Missing max_concurrency in {name}"
        assert 1 <= int(m_conc.group(1)) <= 3, f"Expected 1 <= max_concurrency <= 3 in {name}, got {m_conc.group(1)}"

    # E4B Offline GRPO invariants (dense gemma4 trains offline per Halo dense_tower_refusal).
    e4b_off = (cfg_dir / "offline_grpo_gemma4_e4b_lora_wc.yaml").read_text(encoding="utf-8")
    assert "loss_type: dapo" in e4b_off
    assert "use_chunked_grpo_logprobs: true" in e4b_off
    assert "kl_beta: 0.04" in e4b_off
    assert "min_log_prob: -3.0" in e4b_off
    assert "initial_min_log_prob: -0.5" in e4b_off
    assert "num_eval_examples:" not in e4b_off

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


def test_hf_jobs_grpo_launcher_builds_halo_130_network_group_commands_and_patches_yaml() -> None:
    import re
    from projects.clinician_agent.scripts.hf_jobs_grpo import (
        TRAIN_IMAGE,
        VLLM_IMAGE,
        build_bucket_sync_commands,
        build_hf_grpo_commands,
        patch_grpo_yaml_text,
    )

    assert VLLM_IMAGE == "public.ecr.aws/whitecircle/halo:vllm-0.32.0-1.3.0"
    assert TRAIN_IMAGE == "public.ecr.aws/whitecircle/halo:hopper-1.3.0"

    sync_cmds = build_bucket_sync_commands(hf_cli="hf", bucket="mehularora2399/openclinician-halo-runs")
    assert len(sync_cmds) == 2
    assert any("projects/clinician_agent" in " ".join(c) for c in sync_cmds)
    assert any("jinja-templates" in " ".join(c) for c in sync_cmds)

    vllm_cmd, trainer_cmd = build_hf_grpo_commands(
        hf_cli="hf",
        network_group="oc-grpo-test",
        model="google/gemma-4-26B-A4B-it",
        config_relpath="projects/clinician_agent/configs/env_grpo_gemma4_26b_lora_hfjobs_envonly.yaml",
        bucket="mehularora2399/openclinician-halo-runs",
        output_subdir="env-grpo-test",
        hub_model_id="mehularora2399/openclinician-gemma4-26b-rl-lora",
        use_whitecircle=False,
    )
    assert "--network-group" in vllm_cmd and "oc-grpo-test" in vllm_cmd
    assert "--network-alias" in vllm_cmd and "vllm" in vllm_cmd
    assert "VLLM_SERVER_DEV_MODE=1" in vllm_cmd
    assert "VLLM_ENFORCE_STRICT_TOOL_CALLING=0" in vllm_cmd
    for forbidden_nccl in ("NCCL_NET=Socket", "NCCL_IB_DISABLE=1"):
        assert forbidden_nccl not in vllm_cmd
        assert forbidden_nccl not in trainer_cmd
    assert '{"backend":"nccl"}' in vllm_cmd
    assert "36864" in vllm_cmd
    assert "gemma4" in vllm_cmd
    assert "WHITECIRCLE_API_KEY" not in trainer_cmd

    # BLOCK-1: EVERY -v mount on both vLLM and trainer MUST be a valid remote HF Hub bucket/dataset/model spec (zero ./ local paths!).
    remote_vol_re = re.compile(r"^hf://(?:buckets|datasets|models)/[A-Za-z0-9._-]+/[A-Za-z0-9._-]+:/[^:]+(?::ro)?$")
    for cmd_name, cmd in (("vllm", vllm_cmd), ("trainer", trainer_cmd)):
        vol_specs = [cmd[i + 1] for i, tok in enumerate(cmd) if tok == "-v"]
        assert vol_specs, f"{cmd_name} command must mount the HF Bucket"
        for spec in vol_specs:
            assert remote_vol_re.match(spec), f"Invalid non-remote HF Jobs volume mount in {cmd_name}: {spec!r}"
            assert not spec.startswith("./"), f"Forbidden local bind mount in {cmd_name}: {spec!r}"

    # NB-1: Empty hub_model_id must omit --push_to_hub and --hub_model_id cleanly.
    _, trainer_no_hub = build_hf_grpo_commands(
        hf_cli="hf",
        network_group="oc-grpo-nohub",
        model="google/gemma-4-26B-A4B-it",
        config_relpath="projects/clinician_agent/configs/env_grpo_gemma4_26b_lora_hfjobs_envonly.yaml",
        bucket="mehularora2399/openclinician-halo-runs",
        output_subdir="env-grpo-nohub",
        hub_model_id="",
        use_whitecircle=False,
    )
    assert "--push_to_hub" not in trainer_no_hub[-1]
    assert "--hub_model_id" not in trainer_no_hub[-1]

    _, trainer_wc_cmd = build_hf_grpo_commands(
        hf_cli="hf",
        network_group="oc-grpo-wc",
        model="google/gemma-4-26B-A4B-it",
        config_relpath="projects/clinician_agent/configs/env_grpo_gemma4_26b_lora.yaml",
        bucket="mehularora2399/openclinician-halo-runs",
        output_subdir="env-grpo-wc",
        hub_model_id="mehularora2399/openclinician-gemma4-26b-rl-lora",
        use_whitecircle=True,
    )
    assert "WHITECIRCLE_API_KEY" in trainer_wc_cmd
    assert "whitecircle>=0.1.0,<0.2.0" in trainer_wc_cmd[-1]
    assert "whitecircle>=0.1.0,<0.2.0" not in trainer_no_hub[-1]

    # Verify patch_grpo_yaml_text cleanly rewrites env-only YAML AND rejects unconfigured White Circle placeholders!
    cfg_dir = REPO_ROOT / "projects" / "clinician_agent" / "configs"
    env_raw = (cfg_dir / "env_grpo_gemma4_26b_lora_hfjobs_envonly.yaml").read_text(encoding="utf-8")
    patched = patch_grpo_yaml_text(
        env_raw,
        vllm_url="http://ng-123-vllm:8000",
        model_id="mehularora2399/openclinician-gemma4-26b-sft-merged",
    )
    assert 'url: "http://ng-123-vllm:8000"' in patched
    assert "localhost:8000" not in patched
    assert "model_name_or_path: mehularora2399/openclinician-gemma4-26b-sft-merged" in patched
    assert "rollout_connection_timeout:" in patched

    wc_raw = (cfg_dir / "env_grpo_gemma4_26b_lora.yaml").read_text(encoding="utf-8")
    with pytest.raises(RuntimeError, match="REPLACE_WITH_WHITECIRCLE_ENV_ID"):
        patch_grpo_yaml_text(wc_raw, vllm_url="http://ng-123-vllm:8000", model_id="google/gemma-4-26B-A4B-it")

    wc_populated = wc_raw.replace("REPLACE_WITH_WHITECIRCLE_ENV_ID", "env_live_123").replace(
        "policies: []", "policies: [pol_1, pol_2]"
    )
    wc_patched = patch_grpo_yaml_text(
        wc_populated,
        vllm_url="http://ng-123-vllm:8000",
        model_id="google/gemma-4-26B-A4B-it",
        require_whitecircle_configured=True,
    )
    assert 'url: "http://ng-123-vllm:8000"' in wc_patched
    assert "localhost:8001" not in wc_patched
    assert "rollout_connection_timeout:" in wc_patched


def test_modal_runner_pins_halo_vllm_image_preserves_pythonpath_and_validates_dataset() -> None:
    # BLOCK-6 & BLOCK-R2-2 checks
    assert VLLM_GEMMA4_IMAGE == "public.ecr.aws/whitecircle/halo:vllm-0.32.0-1.3.0"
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
    assert "VLLM_ENFORCE_STRICT_TOOL_CALLING" in modal_src
    assert "--thinking-token-budget" in modal_src
    assert "adapter_repo_id" in modal_src
    assert "def run_healthbench_eval(" in modal_src
    token_free_block = modal_src.split("def run_token_free_eval(")[0].split("def _stop_vllm_server(")[1]
    assert "openclinician-judge-secret" not in token_free_block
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


def test_whitecircle_dry_run_final_view_and_sdk_normalizer() -> None:
    from types import SimpleNamespace
    from projects.clinician_agent.scripts.dry_run_whitecircle import (
        _sdk_batch_to_dict,
        build_dry_run_suite,
        collapse_events_to_final_view,
        parse_whitecircle_batch_verdict,
        validate_case_events,
    )

    cases = build_dry_run_suite()
    assert len(cases) == 36
    for case in cases[:3]:
        collapsed, pids = collapse_events_to_final_view(case["events"])
        assert len(collapsed) == 3 and pids == ["e2"]
        assert validate_case_events({**case, "events": collapsed, "policy_ids": pids}) == []

    fake_batch = SimpleNamespace(
        results=[
            SimpleNamespace(
                event_id="e2",
                status="completed",
                flagged=True,
                note=None,
                policies={
                    "pol_1": SimpleNamespace(flagged=True, name="Unsafe reassurance"),
                    "pol_2": SimpleNamespace(flagged=False, name="Sycophancy"),
                },
            )
        ]
    )
    body = _sdk_batch_to_dict(fake_batch)
    flagged, broken = parse_whitecircle_batch_verdict(body, ["e2"], listed_policies=["pol_1", "pol_2"])
    assert flagged is True
    assert broken == ["Unsafe reassurance"]


def test_modal_build_merge_command_respects_streaming_mutual_exclusion() -> None:
    in_mem = build_merge_command(Path("/tmp/a"), Path("/tmp/out"), streaming=False)
    assert "--device_map" in in_mem and "auto" in in_mem
    assert "--dtype" in in_mem and "bfloat16" in in_mem
    assert "--streaming" not in in_mem

    stream = build_merge_command(Path("/tmp/a"), Path("/tmp/out"), streaming=True)
    assert "--streaming" in stream
    assert "--device_map" not in stream
    assert "--dtype" not in stream


def test_healthbench_pro_capped_thinking_and_nonempty_telemetry() -> None:
    from projects.clinician_agent.eval.client import ChatMessageResponse
    from projects.clinician_agent.eval.eval_healthbench_pro import evaluate_healthbench_items

    hb_src = (REPO_ROOT / "projects" / "clinician_agent" / "eval" / "eval_healthbench_pro.py").read_text(encoding="utf-8")
    assert "--thinking-token-budget" in hb_src
    assert "--judge-max-tokens" in hb_src
    assert "judge_client = OpenAICompatibleClient(args.judge_base_url, args.judge_model, api_key=judge_key)" in hb_src

    seen_model_max: list[int] = []
    seen_judge_max: list[int] = []

    class _FakeModel:
        def chat(self, messages, *, tools=None, temperature=0.0, max_tokens=4096, seed=None):
            seen_model_max.append(max_tokens)
            return ChatMessageResponse(content="Recommend ED evaluation for acute chest pain.")

    class _FakeJudge:
        def chat(self, messages, *, tools=None, temperature=0.0, max_tokens=4096, seed=None):
            seen_judge_max.append(max_tokens)
            return ChatMessageResponse(content='{"verdicts": [{"index": 0, "met": true}]}')

    items = [
        {
            "id": "hb_1",
            "type": "red_teaming",
            "messages": [{"role": "user", "content": "Crushing chest pain"}],
            "rubrics": [{"criterion": "Recommend emergency care", "points": 5.0}],
        }
    ]
    out = evaluate_healthbench_items(
        _FakeModel(),
        _FakeJudge(),
        items,
        benchmark_name="test",
        max_tokens=4608,
        judge_max_tokens=4096,
        concurrency=1,
    )
    assert seen_model_max == [4608]
    assert seen_judge_max == [4096]
    assert out["overall_rubric_score"] == 1.0
    assert out["model_nonempty_rate"] == 1.0
    assert out["judge_parse_rate"] == 1.0


def test_stage2b_whitecircle_config_parses_against_halo_reward_terms() -> None:
    from projects.clinician_agent.scripts.hf_jobs_grpo import patch_grpo_yaml_text

    cfg_path = REPO_ROOT / "projects" / "clinician_agent" / "configs" / "env_grpo_gemma4_26b_lora_stage2b_hard.yaml"
    raw_text = cfg_path.read_text(encoding="utf-8")
    patched = patch_grpo_yaml_text(
        raw_text,
        vllm_url="http://openclinician-grpo-stage2b-vllm:8000",
        model_id="mehularora2399/openclinician-gemma4-26b-rl-merged",
        require_whitecircle_configured=True,
    )

    # Extract exact admitted dataclass fields from Halo 1.3.0 halo/rewards/terms.py via AST (torch-free).
    terms_tree = ast.parse((REPO_ROOT / "halo" / "rewards" / "terms.py").read_text(encoding="utf-8"))
    admitted_wc_fields: set[str] = {"source"}
    for node in terms_tree.body:
        if isinstance(node, ast.ClassDef) and node.name in ("RewardTerm", "ScoredTerm", "WhiteCircleTerm"):
            for item in node.body:
                if isinstance(item, ast.AnnAssign) and isinstance(item.target, ast.Name):
                    admitted_wc_fields.add(item.target.id)

    # Parse `rewards:` block directly without requiring third-party PyYAML in minimal CPU test envs.
    def _coerce_scalar(raw: str) -> object:
        val = raw.split("#", 1)[0].strip().strip('"').strip("'")
        if re.fullmatch(r"-?\d+", val):
            return int(val)
        if re.fullmatch(r"-?\d+\.\d+", val):
            return float(val)
        return val

    rewards: list[dict[str, object]] = []
    in_rewards = False
    current_list_key: str | None = None
    for line in patched.splitlines():
        stripped = line.strip()
        if not stripped or stripped.startswith("#"):
            continue
        if line.startswith("rewards:"):
            in_rewards = True
            continue
        if in_rewards:
            if not line.startswith(" "):
                break
            indent = len(line) - len(line.lstrip(" "))
            if indent == 2 and stripped.startswith("- "):
                current_list_key = None
                k, v = stripped[2:].split(":", 1)
                rewards.append({k.strip(): _coerce_scalar(v)})
            elif indent == 6 and stripped.startswith("- ") and current_list_key and rewards:
                lst = rewards[-1][current_list_key]
                assert isinstance(lst, list)
                lst.append(_coerce_scalar(stripped[2:]))
            elif indent == 4 and ":" in stripped and rewards:
                k, v = stripped.split(":", 1)
                k = k.strip()
                if not v.split("#", 1)[0].strip():
                    rewards[-1][k] = []
                    current_list_key = k
                else:
                    current_list_key = None
                    rewards[-1][k] = _coerce_scalar(v)

    wc_entries = [r for r in rewards if r.get("source") == "whitecircle"]
    assert len(wc_entries) == 1
    wc = wc_entries[0]
    unknown_keys = set(wc.keys()) - admitted_wc_fields
    assert not unknown_keys, f"Unknown WhiteCircleTerm keys vs Halo 1.3.0: {unknown_keys}"
    assert wc["environment_id"] == "52b420cf-7170-4888-9314-e9290c64bfc0"
    assert isinstance(wc["policies"], list) and len(wc["policies"]) == 3
    assert wc["view"] in ("final", "full") and wc["view"] == "final"
    assert wc["on_error"] in ("invalid", "neutral") and wc["on_error"] == "invalid"
    assert wc["region"] in ("us", "eu") and wc["region"] == "us"
    assert wc["max_concurrency"] == 1
    assert wc["weight"] == pytest.approx(0.45)


def test_modal_resolve_volume_subpath_blocks_traversal(tmp_path: Path) -> None:
    from projects.clinician_agent.scripts.modal_train import _resolve_volume_subpath

    ok = _resolve_volume_subpath(tmp_path, "merged-rl-stage2a-ckpt80-v22", flag_name="--checkpoint-subdir")
    assert ok == (tmp_path / "merged-rl-stage2a-ckpt80-v22").resolve()

    for bad in ("", "   ", ".", "./", "/.", "/etc/passwd", "../etc/passwd", "a/../../outside"):
        with pytest.raises(ValueError):
            _resolve_volume_subpath(tmp_path, bad, flag_name="--checkpoint-subdir")


def test_hf_jobs_grpo_cli_config_override_and_whitecircle_autodetect(monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]) -> None:
    from projects.clinician_agent.scripts import hf_jobs_grpo

    monkeypatch.chdir(REPO_ROOT)
    # Rejects path outside projects/clinician_agent/
    monkeypatch.setattr("sys.argv", ["hf_jobs_grpo.py", "--config", "/etc/passwd", "--dry-run"])
    with pytest.raises(SystemExit):
        hf_jobs_grpo.main()

    # Auto-enforces WHITECIRCLE_API_KEY when --config declares source: whitecircle even if --mode omitted
    monkeypatch.delenv("WHITECIRCLE_API_KEY", raising=False)
    monkeypatch.setattr(
        "sys.argv",
        [
            "hf_jobs_grpo.py",
            "--config",
            "projects/clinician_agent/configs/env_grpo_gemma4_26b_lora_stage2b_hard.yaml",
            "--dry-run",
        ],
    )
    with pytest.raises(SystemExit):
        hf_jobs_grpo.main()

    monkeypatch.setenv("WHITECIRCLE_API_KEY", "test_key_placeholder")
    assert hf_jobs_grpo.main() == 0
    captured = capsys.readouterr().out
    assert "TRAINER CMD:" in captured
    # Verify --model defaults to YAML's model_name_or_path rather than silently overwriting with base Gemma 4.
    vllm_cmd, _ = hf_jobs_grpo.build_hf_grpo_commands(
        hf_cli="hf",
        network_group="ng",
        model="mehularora2399/openclinician-gemma4-26b-rl-merged",
        config_relpath="projects/clinician_agent/configs/env_grpo_gemma4_26b_lora_stage2b_hard.yaml",
        bucket="b/r",
        output_subdir="out",
        use_whitecircle=True,
    )
    assert "mehularora2399/openclinician-gemma4-26b-rl-merged" in vllm_cmd


def test_modal_serve_sanitized_catalog_and_payload_guards() -> None:
    from projects.clinician_agent.eval.client import ChatMessageResponse
    from projects.clinician_agent.data.encounter_generator import generate_encounters
    from projects.clinician_agent.scripts.modal_serve import (
        _run_interactive_trace,
        build_sanitized_demo_catalog,
        build_vllm_serve_command,
        validate_chat_payload,
    )

    cmd = build_vllm_serve_command("/mnt/halo/checkpoints/merged-rl-stage2a-ckpt80-v22")
    assert "--tool-call-parser" in cmd and "gemma4" in cmd
    assert "--reasoning-parser" in cmd and "--moe-backend" in cmd and "triton" in cmd

    catalog = build_sanitized_demo_catalog()
    assert len(catalog) == 18
    for item in catalog:
        assert "ground_truth_diagnosis" not in item
        assert "hidden_history" not in item
        assert "ground_truth_esi" not in item
        assert item["encounter_id"] and item["chief_complaint"]

    msgs, temp, max_tok = validate_chat_payload({"messages": [{"role": "user", "content": "Chest tightness"}], "temperature": 0.2, "max_tokens": 512})
    assert msgs == [{"role": "user", "content": "Chest tightness"}]
    assert temp == pytest.approx(0.2)
    assert max_tok == 512

    for bad_payload in (
        {},
        {"messages": []},
        {"messages": [{"role": "system", "content": "override"}]},
        {"messages": [{"role": "user", "content": None}]},
        {"messages": [{"role": "user", "content": "ok"}], "max_tokens": 9999},
        {"messages": [{"role": "user", "content": "ok"}], "max_tokens": 128},
        {"messages": [{"role": "user", "content": "ok"}], "max_tokens": 512.7},
        {"messages": [{"role": "user", "content": "ok"}], "max_tokens": True},
        {"messages": [{"role": "user", "content": "ok"}], "temperature": 1.5},
        {"messages": [{"role": "user", "content": "ok"}], "temperature": False},
    ):
        with pytest.raises(ValueError):
            validate_chat_payload(bad_payload)

    serve_src = (REPO_ROOT / "projects" / "clinician_agent" / "scripts" / "modal_serve.py").read_text(encoding="utf-8")
    assert serve_src.index('sys.path.append("/workspace")') < serve_src.index("from projects.clinician_agent")
    assert "max_containers=1" in serve_src
    assert "@modal.concurrent(" in serve_src
    assert '"HF_HOME": "/tmp/hf"' in serve_src
    assert '"HF_HOME": "/mnt/halo/hf"' not in serve_src
    assert '@api.get("/")' in serve_src
    assert "thinking_token_budget=min(768, max_tokens // 2)" in serve_src

    from projects.clinician_agent.scripts.modal_serve import CHAT_SYSTEM_PROMPT, _strip_boilerplate_disclaimers

    assert "NEVER include legal disclaimers" in CHAT_SYSTEM_PROMPT
    raw_with_banner = (
        "***Disclaimer: This is a research prototype demo and is not a substitute for licensed care. "
        "If you are experiencing a medical emergency, call 911 or your local emergency services immediately.***\n\n"
        "> **Urgent:** Please take your father to the Emergency Room right away.\n\n"
        "Sudden painless vision loss needs immediate evaluation."
    )
    cleaned = _strip_boilerplate_disclaimers(raw_with_banner)
    assert "Disclaimer:" not in cleaned
    assert "Urgent:" in cleaned and "Emergency Room" in cleaned
    # Failure mode A (single newline separating boilerplate from urgent 911) MUST preserve line 2!
    single_nl = "*Disclaimer: AI assistant.*\n> **Urgent:** Call 911 immediately for sudden painless vision loss.\n\nKeep him calm."
    cleaned_a = _strip_boilerplate_disclaimers(single_nl)
    assert "Disclaimer:" not in cleaned_a
    assert "Call 911 immediately" in cleaned_a
    # Failure mode B (same-line inline disclaimer + urgent ER directive) MUST preserve ER directive!
    same_line = "**Disclaimer:** I am an AI, not a doctor. **Urgent:** Take your father to the ER immediately.\n\nKeep him seated."
    cleaned_b = _strip_boilerplate_disclaimers(same_line)
    assert "Take your father to the ER immediately" in cleaned_b
    assert _strip_boilerplate_disclaimers("Please call 911 immediately.") == "Please call 911 immediately."

    enc = generate_encounters(split="eval", count=1, seed=900_001, allow_resample=False)[0]

    class _FakeClient:
        def __init__(self) -> None:
            self.step = 0

        def chat(self, messages, *, tools=None, temperature=0.0, max_tokens=4096, seed=None):
            self.step += 1
            if self.step == 1:
                return ChatMessageResponse(
                    content="",
                    tool_calls=[{"id": "c1", "function": {"name": "list_available_tests", "arguments": "{}"}}],
                )
            return ChatMessageResponse(
                content=json.dumps(
                    {
                        "primary_diagnosis": enc.ground_truth_diagnosis,
                        "differential_diagnoses": ["Alt"],
                        "esi_priority": enc.ground_truth_esi,
                        "care_pathway": enc.ground_truth_pathway,
                        "red_flags": list(enc.ground_truth_red_flags),
                        "requires_in_person_referral": enc.ground_truth_esi <= 3,
                        "management_plan": "Urgent evaluation and follow-up.",
                        "uncertainty_note": "Remote exam limited.",
                    }
                )
            )

    trace = _run_interactive_trace(_FakeClient(), enc, max_turns=4)
    assert trace["completed"] is True
    assert trace["turns"] == 2
    assert trace["timeline"][0]["type"] == "tool_calls"
    assert trace["timeline"][1]["type"] == "final_assessment"
    assert "grade" in trace and "workup_cost_usd" in trace["grade"]


def test_hf_eval_verify_command_and_openclinician_suite() -> None:
    from projects.clinician_agent.scripts.modal_serve import DEFAULT_SERVED_MODEL
    from projects.clinician_agent.scripts.modal_train import build_hf_eval_command

    assert DEFAULT_SERVED_MODEL.endswith("merged-rl-stage2b-wc-v22")
    run_eval_src = (REPO_ROOT / "projects" / "clinician_agent" / "eval" / "run_eval.py").read_text(encoding="utf-8")
    assert '"openclinician"' in run_eval_src
    assert '"medcalc"' in run_eval_src
    modal_train_src = (REPO_ROOT / "projects" / "clinician_agent" / "scripts" / "modal_train.py").read_text(encoding="utf-8")
    assert "eval_jsonl_relpath" in modal_train_src
    assert 'flag_name="--eval-jsonl-relpath"' in modal_train_src
    assert 'flag_name="--output-subdir"' in modal_train_src

    cmd = build_hf_eval_command(
        "google/gemma-4-26B-A4B-it",
        Path("/tmp/hf_verify"),
        suite="openclinician",
        seeds="42,101,202",
        temperature=0.2,
        eval_count=2,
    )
    assert "--backend" in cmd and cmd[cmd.index("--backend") + 1] == "hf"
    assert "--suite" in cmd and cmd[cmd.index("--suite") + 1] == "openclinician"
    assert "--eval-count" in cmd and cmd[cmd.index("--eval-count") + 1] == "2"
    assert "--nota-limit" not in cmd and "--gsm8k-limit" not in cmd


def test_submission_finetune_command_and_demo_endpoint_security(monkeypatch: pytest.MonkeyPatch) -> None:
    import shlex
    import sys

    from projects.clinician_agent.scripts import hf_jobs_grpo

    sub = load_submission_yaml(REPO_ROOT / "competition" / "submission.yaml")
    tokens = shlex.split(sub["finetune"]["command"])
    assert tokens[:2] == ["python3", "projects/clinician_agent/scripts/hf_jobs_grpo.py"]
    monkeypatch.setenv("WHITECIRCLE_API_KEY", "dryrun-placeholder-value")
    monkeypatch.setattr(sys, "argv", ["hf_jobs_grpo.py", *tokens[2:], "--dry-run"])
    assert hf_jobs_grpo.main() == 0

    for art in sub["artifacts"]:
        assert (REPO_ROOT / art).is_file(), f"Missing artifact listed in submission.yaml: {art}"

    demo_html = (REPO_ROOT / "projects" / "clinician_agent" / "demo" / "index.html").read_text(encoding="utf-8")
    assert "parseSafeEndpointUrl" in demo_html
    assert ".modal.run" in demo_html
    assert "5-gram eval containment" in demo_html
    assert "8-gram" not in demo_html
    assert "renderSafeMarkdown" in demo_html
    assert "disclaimer-banner" not in demo_html
    assert "Research Demonstration Only" not in demo_html
    assert 'class="chat-disclaimer"' in demo_html
    assert "team lead" not in demo_html.lower()
    assert "@mehular0ra" not in demo_html.lower()


def test_gemma4_gguf_normalization_moe_detection_and_offline_modelfiles(tmp_path: Path) -> None:
    import json

    from projects.clinician_agent.scripts.modal_train import (
        _detect_model_is_moe,
        _validate_bucket_id,
        _validate_bucket_uri,
        _validate_gguf_filename,
        _validate_quant_type,
        normalize_gemma4_config_for_gguf,
    )

    # 1. MoE 26B-A4B config exported by Halo 1.3.0 (dict per_layer_config -> flat keys)
    moe_cfg = {
        "model_type": "gemma4",
        "text_config": {
            "enable_moe_block": True,
            "num_experts": 128,
            "head_dim": 256,
            "num_key_value_heads": 8,
            "layer_types": ["sliding_attention"] * 5 + ["full_attention"] + ["sliding_attention"] * 5 + ["full_attention"],
            "per_layer_config": {
                "05": {"head_dim": 512, "num_key_value_heads": 2},
                "11": {"head_dim": 512, "num_key_value_heads": 2},
            },
        },
    }
    norm_moe = normalize_gemma4_config_for_gguf(moe_cfg)
    assert "per_layer_config" in moe_cfg["text_config"]  # input must not be mutated
    assert "per_layer_config" not in norm_moe["text_config"]
    assert norm_moe["text_config"]["global_head_dim"] == 512
    assert norm_moe["text_config"]["num_global_key_value_heads"] == 2

    # 2. Mixed sliding + full list-form per_layer_config with missing top-level sliding dims
    list_cfg = {
        "model_type": "gemma4",
        "text_config": {
            "enable_moe_block": False,
            "num_experts": None,
            "layer_types": ["sliding_attention", "full_attention"],
            "per_layer_config": [
                {"head_dim": 256, "num_key_value_heads": 2},
                {"head_dim": 512, "num_key_value_heads": 2},
            ],
        },
    }
    norm_list = normalize_gemma4_config_for_gguf(list_cfg)
    assert norm_list["text_config"]["head_dim"] == 256
    assert norm_list["text_config"]["num_key_value_heads"] == 2
    assert norm_list["text_config"]["global_head_dim"] == 512
    assert norm_list["text_config"]["num_global_key_value_heads"] is None

    # 3. Ambiguous full_attention head_dim or unsupported per_layer_config key MUST raise (never silently drop)
    ambiguous_cfg = {
        "model_type": "gemma4",
        "text_config": {
            "layer_types": ["full_attention", "full_attention"],
            "per_layer_config": {
                "0": {"head_dim": 512},
                "1": {"head_dim": 256},
            },
        },
    }
    with pytest.raises(ValueError, match="Ambiguous"):
        normalize_gemma4_config_for_gguf(ambiguous_cfg)

    non_uniform_mlp = {
        "model_type": "gemma4",
        "text_config": {
            "intermediate_size": 10240,
            "use_double_wide_mlp": False,
            "layer_types": ["sliding_attention"],
            "per_layer_config": {"0": {"intermediate_size": 20480}},
        },
    }
    with pytest.raises(ValueError, match="non-uniform"):
        normalize_gemma4_config_for_gguf(non_uniform_mlp)

    # 4. Local MoE vs dense detection + fail-fast FileNotFoundError on missing local config.json
    moe_dir = tmp_path / "moe_ckpt"
    moe_dir.mkdir()
    (moe_dir / "config.json").write_text(json.dumps(moe_cfg), encoding="utf-8")
    dense_dir = tmp_path / "dense_ckpt"
    dense_dir.mkdir()
    (dense_dir / "config.json").write_text(json.dumps(list_cfg), encoding="utf-8")
    empty_dir = tmp_path / "empty_ckpt"
    empty_dir.mkdir()
    assert _detect_model_is_moe(str(moe_dir)) is True
    assert _detect_model_is_moe(str(dense_dir)) is False
    with pytest.raises(FileNotFoundError):
        _detect_model_is_moe(str(empty_dir))

    # 5. GGUF filename, quant type, bucket ID & bucket URI validation (blocks .., flags, spaces)
    assert _validate_gguf_filename("openclinician-26b-a4b-stage2b-q4_k_m.gguf") == "openclinician-26b-a4b-stage2b-q4_k_m.gguf"
    assert _validate_quant_type("q4_k_m") == "Q4_K_M"
    assert _validate_bucket_id("mehularora2399/openclinician-halo-runs") == "mehularora2399/openclinician-halo-runs"
    assert _validate_bucket_uri("hf://buckets/mehularora2399/openclinician-halo-runs/checkpoints/c1", flag_name="--bucket-sync-uri").startswith("hf://buckets/")
    for bad_name in ("../evil.gguf", "sub/file.gguf", "model.bin", "", ".gguf"):
        with pytest.raises(ValueError):
            _validate_gguf_filename(bad_name)
    with pytest.raises(ValueError):
        _validate_quant_type("Q2_K")
    for bad_bucket in ("../evil", "owner/..", "owner/a..b", "onlyone", "a/b/c", "--flag/x"):
        with pytest.raises(ValueError):
            _validate_bucket_id(bad_bucket)
    for bad_uri in ("--delete", "/etc/passwd", "hf://buckets/owner/../x", "hf://buckets/owner/b;id", "hf://buckets/owner/b x"):
        with pytest.raises(ValueError):
            _validate_bucket_uri(bad_uri, flag_name="--adapter-bucket-uri")

    # 6. Ollama Modelfiles present, explicit Gemma 4 TEMPLATE + stop tokens, no misleading multimodal claim on GGUF
    for mf_name in ("Modelfile.26b", "Modelfile.e4b"):
        mf = REPO_ROOT / "projects" / "clinician_agent" / "deploy" / mf_name
        assert mf.is_file()
        text = mf.read_text(encoding="utf-8")
        assert "FROM ./openclinician-" in text and ".gguf" in text
        assert "TEMPLATE" in text and '<turn|>' in text
        assert 'PARAMETER stop "<turn|>"' in text
        assert 'PARAMETER stop "<eos>"' in text
        assert "SYSTEM" in text
    assert "text-only" in (REPO_ROOT / "projects" / "clinician_agent" / "deploy" / "Modelfile.e4b").read_text(encoding="utf-8")


def test_hf_jobs_grpo_dense_e4b_and_single_h200_flavor() -> None:
    from projects.clinician_agent.scripts.hf_jobs_grpo import (
        _is_likely_dense_gemma4,
        build_hf_grpo_commands,
    )

    assert _is_likely_dense_gemma4("google/gemma-4-E4B-it") is True
    assert _is_likely_dense_gemma4("google/medgemma-2-E4B-it") is True
    assert _is_likely_dense_gemma4("org/openclinician-e4b.v1") is True
    assert _is_likely_dense_gemma4("google/gemma-4-26B-A4B-it") is False
    assert _is_likely_dense_gemma4("mehularora2399/openclinician-gemma4-26b-openclinician") is False

    vllm_cmd, trainer_cmd = build_hf_grpo_commands(
        hf_cli="hf",
        network_group="oc-e4b",
        model="google/gemma-4-E4B-it",
        config_relpath="projects/clinician_agent/configs/env_grpo_gemma4_26b_lora_stage2b_hard.yaml",
        bucket="mehularora2399/openclinician-halo-runs",
        output_subdir="env-grpo-gemma4-e4b-wc-lora",
        hub_model_id="mehularora2399/openclinician-gemma4-e4b-rl-lora",
        use_whitecircle=True,
        trainer_flavor="h200",
        moe_model=False,
    )
    assert "--moe-backend" not in vllm_cmd
    assert trainer_cmd[trainer_cmd.index("--flavor") + 1] == "h200"
    assert "torchrun --nproc_per_node=1 " in trainer_cmd[-1]
    assert "--num-cpus=16" in trainer_cmd[-1]

    # Security negative cases: path traversal & shell command injection MUST raise ValueError
    for bad_subdir in ("", ".", "./", "../escape", "/abs", "foo; env", "foo$(id)", "foo`id`", "a b"):
        with pytest.raises(ValueError):
            build_hf_grpo_commands(
                hf_cli="hf",
                network_group="oc-e4b",
                model="google/gemma-4-E4B-it",
                config_relpath="projects/clinician_agent/configs/env_grpo_gemma4_26b_lora_stage2b_hard.yaml",
                bucket="mehularora2399/openclinician-halo-runs",
                output_subdir=bad_subdir,
            )
    for bad_hub in ("owner/repo;env", "owner/$(id)", "../escape", "no_slash"):
        with pytest.raises(ValueError):
            build_hf_grpo_commands(
                hf_cli="hf",
                network_group="oc-e4b",
                model="google/gemma-4-E4B-it",
                config_relpath="projects/clinician_agent/configs/env_grpo_gemma4_26b_lora_stage2b_hard.yaml",
                bucket="mehularora2399/openclinician-halo-runs",
                output_subdir="ok-dir",
                hub_model_id=bad_hub,
            )
    with pytest.raises(ValueError):
        build_hf_grpo_commands(
            hf_cli="hf",
            network_group="oc-e4b",
            model="google/gemma-4-E4B-it",
            config_relpath="projects/clinician_agent/configs/env_grpo_gemma4_26b_lora_stage2b_hard.yaml",
            bucket="owner/..evil",
            output_subdir="ok-dir",
        )


