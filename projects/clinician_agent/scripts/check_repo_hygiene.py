#!/usr/bin/env python3
"""Pre-push hygiene and Halo Competition compliance checker.

Audits both working tree AND git commit history since ``base_commit``:
1. Parses and validates ``competition/submission.yaml`` (exact top-level + nested keys, scalar types,
   and 40-char hex ``base_commit``). Uses ``yaml.safe_load`` when installed, plus a strict built-in
   nested YAML validator so bare hosts without PyYAML still enforce full schema & syntax checks.
2. Enforces Halo size caps: no blob > 10 MB (working tree OR git history ``base_commit..HEAD``),
   total changed files <= 100 MB.
3. Blocks secrets/API keys across working tree AND commit diffs since ``base_commit``.
4. Blocks chat conversations, transcripts, scratch files, `.env` files, and private keys.
5. Rejects git submodules (mode 160000), nested `.git` folders, and unauthorized symlinks.
"""

from __future__ import annotations

import json
import re
import subprocess
import sys
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[3]
MAX_FILE_BYTES = 10 * 1024 * 1024
MAX_TOTAL_CHANGED_BYTES = 100 * 1024 * 1024

ALLOWED_SYMLINKS = {".claude/skills", ".agents/skills"}

FORBIDDEN_FILENAME_PATTERNS = (
    re.compile(r"(^|/)conversations?(/|$)", re.IGNORECASE),
    re.compile(r"conversation", re.IGNORECASE),
    re.compile(r"transcript", re.IGNORECASE),
    re.compile(r"(^|/)scratch(/|$)", re.IGNORECASE),
    re.compile(r"(^|/)keys(/|$)", re.IGNORECASE),
    re.compile(r"\.(?:secret|pem|key)$", re.IGNORECASE),
    re.compile(r"(^|/)\.env($|\.)", re.IGNORECASE),
)

SECRET_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = (
    ("OpenAI / Anthropic key", re.compile(r"\bsk-(?:ant-|proj-|live-)?[A-Za-z0-9_-]{20,}\b")),
    ("OpenRouter key", re.compile(r"\bsk-or-v1-[A-Za-z0-9]{20,}\b")),
    ("HuggingFace token", re.compile(r"\bhf_[A-Za-z0-9]{20,}\b")),
    ("White Circle key", re.compile(r"\bwc(?:us|eu)?-[A-Za-z0-9_-]{16,}\b")),
    ("Firecrawl key", re.compile(r"\bfc-[A-Za-z0-9]{20,}\b")),
    ("Google API key", re.compile(r"\bAIza[0-9A-Za-z_-]{30,}\b")),
    ("Modal token", re.compile(r"\b(?:ak|as)-[A-Za-z0-9]{20,}\b")),
    ("GitHub PAT", re.compile(r"\b(?:ghp|gho|ghu|ghs|ghr)_[A-Za-z0-9]{20,}\b")),
    ("GitHub fine-grained PAT", re.compile(r"\bgithub_pat_[A-Za-z0-9_]{20,}\b")),
    ("AWS Access Key", re.compile(r"\bAKIA[0-9A-Z]{16}\b")),
    ("Private key block", re.compile(r"-----BEGIN (?:RSA |EC |OPENSSH )?PRIVATE KEY-----")),
)

# Exact Halo Competition submission.yaml schema (top-level and nested mappings).
SUBMISSION_SCHEMA: dict[str, Any] = {
    "schema": int,
    "track": str,
    "partner_tracks": list,
    "title": str,
    "description": str,
    "base_commit": str,
    "run": {
        "command": str,
        "config": str,
        "gpus": int,
        "hardware": str,
        "minutes": (int, float, type(None)),
    },
    "result": {
        "metric": str,
        "unit": str,
        "baseline": (int, float, type(None)),
        "value": (int, float, type(None)),
        "repeats": (int, type(None)),
        "seed": (int, type(None)),
        "conditions": str,
        "points": list,
    },
    "optimization": {
        "category": str,
        "dataset": str,
        "subset": str,
        "dataset_reason": str,
        "post": str,
    },
    "finetune": {
        "checkpoint": str,
        "recipe": str,
        "command": str,
        "dataset": str,
        "dataset_code": str,
        "generated_with": list,
        "eval_command": str,
        "eval_data": str,
        "post": str,
    },
    "partner": {
        "used": str,
        "url": str,
        "video": str,
    },
    "final_review": bool,
    "trajectories": list,
    "builds_on": list,
    "writeup": str,
    "artifacts": list,
    "agents": list,
    "notes": str,
    "limitations": str,
    "extra": dict,
}


def _strip_yaml_comment(line: str) -> str:
    in_single = False
    in_double = False
    escaped = False
    for idx, ch in enumerate(line):
        if escaped:
            escaped = False
            continue
        if ch == "\\" and in_double:
            escaped = True
            continue
        if ch == "'" and not in_double:
            in_single = not in_single
        elif ch == '"' and not in_single:
            in_double = not in_double
        elif ch == "#" and not in_single and not in_double:
            if idx == 0 or line[idx - 1].isspace():
                return line[:idx].rstrip()
    return line.rstrip()


def _parse_yaml_scalar(raw: str) -> Any:
    val = raw.strip()
    if val in ("null", "~", ""):
        return None
    if val == "true":
        return True
    if val == "false":
        return False
    if val == "[]":
        return []
    if val == "{}":
        return {}
    if (val.startswith('"') and val.endswith('"')) or (val.startswith("'") and val.endswith("'")):
        if val.startswith('"'):
            return json.loads(val)
        return val[1:-1].replace("''", "'")
    if re.fullmatch(r"-?\d+", val):
        return int(val)
    if re.fullmatch(r"-?\d+\.\d+(?:[eE][+-]?\d+)?", val):
        return float(val)
    if val.startswith("[") or val.startswith("{"):
        try:
            return json.loads(val)
        except json.JSONDecodeError:
            return val
    return val


def _fallback_parse_yaml(text: str) -> dict[str, Any]:
    """Strict 2-level YAML parser for Halo's submission.yaml when PyYAML is not installed."""
    root: dict[str, Any] = {}
    current_section: str | None = None
    current_list: list[Any] | None = None

    for lineno, raw_line in enumerate(text.splitlines(), start=1):
        if "\t" in raw_line:
            raise ValueError(f"Line {lineno}: tabs are forbidden in YAML")
        line = _strip_yaml_comment(raw_line)
        if not line.strip():
            continue

        indent = len(line) - len(line.lstrip(" "))
        stripped = line.lstrip(" ")

        if indent == 0:
            current_list = None
            m = re.match(r"^([A-Za-z0-9_]+)\s*:(.*)$", stripped)
            if not m:
                raise ValueError(f"Line {lineno}: invalid top-level YAML entry: {stripped!r}")
            key, rest = m.group(1), m.group(2).strip()
            if rest == "":
                root[key] = {}
                current_section = key
            else:
                root[key] = _parse_yaml_scalar(rest)
                current_section = None
        elif indent >= 2:
            if current_section is None:
                raise ValueError(f"Line {lineno}: unexpected indentation without parent key")
            if stripped.startswith("- "):
                item_val = _parse_yaml_scalar(stripped[2:])
                if current_list is None:
                    if root[current_section] == {}:
                        root[current_section] = []
                    if not isinstance(root[current_section], list):
                        raise ValueError(f"Line {lineno}: list item inside non-list section {current_section!r}")
                    current_list = root[current_section]
                current_list.append(item_val)
            else:
                m = re.match(r"^([A-Za-z0-9_]+)\s*:(.*)$", stripped)
                if not m:
                    raise ValueError(f"Line {lineno}: invalid nested YAML entry: {stripped!r}")
                subkey, rest = m.group(1), m.group(2).strip()
                if not isinstance(root[current_section], dict):
                    raise ValueError(f"Line {lineno}: mapping entry inside non-dict section {current_section!r}")
                if rest == "":
                    # Nested list header under a mapping key (e.g., result.points)
                    root[current_section][subkey] = []
                    current_list = root[current_section][subkey]
                else:
                    root[current_section][subkey] = _parse_yaml_scalar(rest)
                    current_list = None
        else:
            raise ValueError(f"Line {lineno}: invalid odd indentation ({indent})")

    return root


def load_submission_yaml(path: Path) -> dict[str, Any]:
    text = path.read_text(encoding="utf-8")
    try:
        import yaml  # type: ignore[import-not-found]

        parsed = yaml.safe_load(text)
    except ModuleNotFoundError:
        parsed = _fallback_parse_yaml(text)
    if not isinstance(parsed, dict):
        raise ValueError("competition/submission.yaml must parse to a YAML mapping")
    return parsed


def validate_submission_data(data: dict[str, Any]) -> tuple[list[str], str | None]:
    errors: list[str] = []
    expected_top = set(SUBMISSION_SCHEMA.keys())
    actual_top = set(data.keys())
    if actual_top - expected_top:
        errors.append(f"submission.yaml has unknown top-level keys: {sorted(actual_top - expected_top)}")
    if expected_top - actual_top:
        errors.append(f"submission.yaml missing template keys: {sorted(expected_top - actual_top)}")

    for key, spec in SUBMISSION_SCHEMA.items():
        if key not in data:
            continue
        val = data[key]
        if isinstance(spec, dict):
            if not isinstance(val, dict):
                errors.append(f"submission.yaml.{key} must be a mapping, got {type(val).__name__}")
                continue
            extra_sub = set(val.keys()) - set(spec.keys())
            missing_sub = set(spec.keys()) - set(val.keys())
            if extra_sub:
                errors.append(f"submission.yaml.{key} has unknown nested keys: {sorted(extra_sub)}")
            if missing_sub:
                errors.append(f"submission.yaml.{key} missing template keys: {sorted(missing_sub)}")
            for subk, sub_type in spec.items():
                if subk not in val:
                    continue
                subv = val[subk]
                # Reject bool where int is expected (bool is subclass of int in Python).
                if isinstance(subv, bool) and sub_type is not bool and (not isinstance(sub_type, tuple) or bool not in sub_type):
                    errors.append(f"submission.yaml.{key}.{subk} got bool instead of {sub_type}")
                elif not isinstance(subv, sub_type):
                    errors.append(f"submission.yaml.{key}.{subk} expected {sub_type}, got {type(subv).__name__}")
        else:
            if isinstance(val, bool) and spec is not bool:
                errors.append(f"submission.yaml.{key} got bool instead of {spec}")
            elif not isinstance(val, spec):
                errors.append(f"submission.yaml.{key} expected {spec}, got {type(val).__name__}")

    extra_block = data.get("extra")
    if isinstance(extra_block, dict):
        for ek, ev in extra_block.items():
            if not isinstance(ev, str):
                errors.append(f"submission.yaml.extra.{ek} must be a quoted string, got {type(ev).__name__}")

    base_commit = data.get("base_commit")
    if not isinstance(base_commit, str) or not re.fullmatch(r"[0-9a-f]{40}", base_commit):
        errors.append("submission.yaml.base_commit must be a 40-char lowercase hex SHA")
        base_commit = None

    return errors, base_commit


def _git(*args: str, cwd: Path = REPO_ROOT) -> str:
    proc = subprocess.run(["git", *args], cwd=cwd, capture_output=True, text=True, check=True)
    return proc.stdout


def _check_git_history_and_submodules(base_commit: str | None, errors: list[str], cwd: Path = REPO_ROOT) -> None:
    # 1. Reject git submodules (mode 160000).
    stage_lines = _git("ls-files", "--stage", cwd=cwd).splitlines()
    for line in stage_lines:
        if line.startswith("160000 "):
            errors.append(f"Disallowed git submodule tracked in repo: {line}")

    # 2. Reject nested vendored .git folders outside REPO_ROOT/.git.
    for nested_git in cwd.rglob(".git"):
        if nested_git == cwd / ".git":
            continue
        errors.append(f"Disallowed vendored .git directory: {nested_git.relative_to(cwd)}")

    if not base_commit:
        return

    # 3. Audit every blob introduced in commits base_commit..HEAD for Halo's 10 MB file cap.
    rev_out = _git("rev-list", "--objects", f"{base_commit}..HEAD", cwd=cwd)
    oids = [line.split()[0] for line in rev_out.splitlines() if line.strip()]
    if oids:
        cat_proc = subprocess.run(
            ["git", "cat-file", "--batch-check=%(objecttype) %(objectsize) %(objectname)"],
            cwd=cwd,
            input="\n".join(oids) + "\n",
            capture_output=True,
            text=True,
            check=True,
        )
        oid_to_path = {
            line.split()[0]: (line.split(maxsplit=1)[1] if len(line.split()) > 1 else line.split()[0])
            for line in rev_out.splitlines()
            if line.strip()
        }
        for line in cat_proc.stdout.splitlines():
            parts = line.split()
            if len(parts) == 3 and parts[0] == "blob":
                size = int(parts[1])
                oid = parts[2]
                if size > MAX_FILE_BYTES:
                    errors.append(
                        f"Commit history blob exceeds 10 MB ({size / (1024 * 1024):.2f} MB): {oid_to_path.get(oid, oid)}"
                    )

    # 4. Scan added lines across commit history diffs base_commit..HEAD for secrets.
    diff_out = _git("log", "-p", "--no-color", f"{base_commit}..HEAD", "--", ":(exclude)projects/clinician_agent/scripts/check_repo_hygiene.py", cwd=cwd)
    for line in diff_out.splitlines():
        if not line.startswith("+") or line.startswith("+++"):
            continue
        for label, pat in SECRET_PATTERNS:
            if pat.search(line):
                errors.append(f"Potential secret ({label}) detected in git commit history since {base_commit[:12]}")
                break


def _candidate_files(base_commit: str | None, cwd: Path = REPO_ROOT) -> list[str]:
    files: set[str] = set()
    if base_commit:
        out = _git("diff", "--name-only", base_commit, cwd=cwd)
        files.update(line.strip() for line in out.splitlines() if line.strip())
    untracked = _git("ls-files", "--others", "--exclude-standard", cwd=cwd)
    files.update(line.strip() for line in untracked.splitlines() if line.strip())
    return sorted(files)


def run_hygiene_check(cwd: Path = REPO_ROOT) -> tuple[bool, list[str], str]:
    errors: list[str] = []
    sub_path = cwd / "competition" / "submission.yaml"
    base_commit: str | None = None
    if not sub_path.exists():
        errors.append("Missing competition/submission.yaml")
    else:
        try:
            sub_data = load_submission_yaml(sub_path)
            sub_errors, base_commit = validate_submission_data(sub_data)
            errors.extend(sub_errors)
        except Exception as exc:
            errors.append(f"Failed to parse competition/submission.yaml: {exc}")

    _check_git_history_and_submodules(base_commit, errors, cwd=cwd)
    files = _candidate_files(base_commit, cwd=cwd)

    total_bytes = 0
    for rel in files:
        if rel == ".env.example":
            continue
        for pat in FORBIDDEN_FILENAME_PATTERNS:
            if pat.search(rel):
                errors.append(f"Forbidden file path (conversation/transcript/scratch/secret/env): {rel}")
                break

        full = cwd / rel
        if full.is_symlink():
            if rel not in ALLOWED_SYMLINKS:
                errors.append(f"Disallowed symlink: {rel}")
            continue
        if not full.is_file():
            continue

        size = full.stat().st_size
        total_bytes += size
        if size > MAX_FILE_BYTES:
            errors.append(f"File exceeds 10 MB Halo limit ({size / (1024 * 1024):.2f} MB): {rel}")

        if rel == "projects/clinician_agent/scripts/check_repo_hygiene.py":
            continue

        try:
            content = full.read_text(encoding="utf-8")
        except UnicodeDecodeError:
            continue

        for label, pat in SECRET_PATTERNS:
            if pat.search(content):
                errors.append(f"Potential secret ({label}) detected in {rel}")

    if total_bytes > MAX_TOTAL_CHANGED_BYTES:
        errors.append(
            f"Total changed files exceed 100 MB Halo limit ({total_bytes / (1024 * 1024):.2f} MB)"
        )

    summary = (
        f"HYGIENE CHECK PASSED: {len(files)} changed/new files, "
        f"{total_bytes / 1024:.1f} KiB total, base_commit={base_commit}"
    )
    return (len(errors) == 0), errors, summary


def main() -> int:
    ok, errors, summary = run_hygiene_check(REPO_ROOT)
    if not ok:
        print("HYGIENE CHECK FAILED:", file=sys.stderr)
        for err in errors:
            print(f"  - {err}", file=sys.stderr)
        return 1
    print(summary)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
