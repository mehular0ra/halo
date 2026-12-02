"""Unit tests for Halo repo hygiene validator and HaloClinicianEnvironment contract invariants."""

from __future__ import annotations

import ast
from pathlib import Path

from projects.clinician_agent.scripts.check_repo_hygiene import (
    REPO_ROOT,
    load_submission_yaml,
    run_hygiene_check,
    validate_submission_data,
)


def test_submission_yaml_validates_strict_nested_schema() -> None:
    sub_path = REPO_ROOT / "competition" / "submission.yaml"
    data = load_submission_yaml(sub_path)
    errors, base_commit = validate_submission_data(data)
    assert errors == [], f"Unexpected errors: {errors}"
    assert base_commit == "e4048dd7cbbfbc71dacf58281fa0f9063675af9f"
    assert data["track"] == "ft-gemma"
    assert data["final_review"] is False
    assert data["extra"]["model"] == "google/gemma-4-26B-A4B-it"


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


def test_halo_env_source_matches_halo_130_contract() -> None:
    """Verify HaloClinicianEnvironment AST obeys Halo 1.3.0 NativeToolUseEnvironment invariants on CPU hosts."""
    halo_env_path = Path(REPO_ROOT) / "projects" / "clinician_agent" / "env" / "halo_env.py"
    src = halo_env_path.read_text(encoding="utf-8")
    tree = ast.parse(src)

    cls_nodes = [n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == "HaloClinicianEnvironment"]
    assert len(cls_nodes) == 1, "HaloClinicianEnvironment must be defined at module scope"
    cls = cls_nodes[0]

    # Must subclass sync NativeToolUseEnvironment (not AsyncNativeToolUseEnvironment).
    base_names = [b.id for b in cls.bases if isinstance(b, ast.Name)]
    assert "NativeToolUseEnvironment" in base_names
    assert "AsyncNativeToolUseEnvironment" not in base_names

    # Must use active_trajectory() (not nonexistent _current_trajectory()) and never define _compute_reward.
    assert "_current_trajectory" not in src
    assert "self.active_trajectory()" in src
    method_names = {n.name for n in cls.body if isinstance(n, ast.FunctionDef)}
    assert "_compute_reward" not in method_names
    assert {"_reset_single", "_grade_episode", "_scoring_reference", "rollout_metrics"} <= method_names

    # Must declare DEFAULT_TOOL_SUCCESS_REWARD = 0.0, requires_answer = True, SHAPING_COMPONENTS.
    assert "DEFAULT_TOOL_SUCCESS_REWARD = 0.0" in src
    assert "requires_answer = True" in src
    assert "SHAPING_COMPONENTS" in src
    assert "metrics=" not in src  # EpisodeGrade takes (objective, shaping), never metrics=
    assert '_SESSION_KEY = "_clinician_session"' in src
    assert '_METRICS_KEY = "clinical_metrics"' in src
    assert "SOLVE_RATE_KEY" in src
