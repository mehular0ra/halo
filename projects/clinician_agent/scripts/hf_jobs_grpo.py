"""Launch 2-container Async Environmental GRPO for OpenClinician on Hugging Face Jobs Network Groups.

Verified against Halo 1.3.0 ``human-docs/huggingface-jobs.md#online-grpo-in-a-network-group`` and
``docker-compose.vllm.yml``:
- Code & Gemma 4 chat template are synced once into the private HF Bucket via ``hf buckets sync``,
  so BOTH containers mount ONLY remote HF Hub bucket volumes (zero local ``./`` bind mounts):
  - Container 1 (``1x h200``): ``public.ecr.aws/whitecircle/halo:vllm-0.32.0-1.3.0`` mounting
    ``hf://buckets/<bucket>:/outputs:ro``, serving Gemma 4 with ``--weight-transfer-config '{"backend":"nccl"}'``,
    ``--moe-backend triton`` (MoE models only; omitted for dense E4B/E2B/31B via ``--architecture``),
    ``VLLM_ENFORCE_STRICT_TOOL_CALLING=0``, ``--return-tokens-as-token-ids``,
    ``--logprobs-mode processed_logprobs``, ``--max-model-len 36864``, and Gemma 4 tool/reasoning parsers.
  - Container 2 (``h200`` or ``h200x2`` via ``--trainer-flavor``): ``public.ecr.aws/whitecircle/halo:hopper-1.3.0``
    joining the same ``--network-group``, mounting ``hf://buckets/<bucket>:/outputs``, resolving
    ``http://${HF_NETWORK_GROUP_PREFIX:-}vllm:8000`` into the GRPO YAML, waiting for vLLM ``/health``,
    and running ``torchrun --nproc_per_node={1|2} launch_env_grpo.py``.

Supports both ``--mode env-only`` (direct Env-GRPO baseline ablation) and ``--mode whitecircle``
(full Env-GRPO + White Circle clinical safety policies). Remember to cancel the vLLM job as soon
as the trainer job completes so the idle H200 stops billing.
"""

from __future__ import annotations

import argparse
import os
import re
import shlex
import shutil
import subprocess
from pathlib import Path

VLLM_IMAGE = "public.ecr.aws/whitecircle/halo:vllm-0.32.0-1.3.0"
TRAIN_IMAGE = "public.ecr.aws/whitecircle/halo:hopper-1.3.0"
DEFAULT_CODE_PREFIX = "openclinician_code"
_SAFE_SEGMENT_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]*$")


def _validate_safe_relpath(value: str, *, flag_name: str) -> str:
    cleaned = value.strip().strip("/") if flag_name == "--code-prefix" else value.strip()
    if not cleaned or cleaned.startswith("/") or any(ch.isspace() for ch in cleaned):
        raise ValueError(f"Invalid {flag_name} {value!r}; expected safe relative path without whitespace.")
    parts = cleaned.split("/")
    if any(not _SAFE_SEGMENT_RE.fullmatch(p) or p in (".", "..") or ".." in p for p in parts):
        raise ValueError(
            f"Invalid {flag_name} {value!r}; each path segment must match [A-Za-z0-9][A-Za-z0-9._-]* without '..'."
        )
    return cleaned


def _validate_repo_or_bucket_id(value: str, *, flag_name: str) -> str:
    cleaned = value.strip()
    parts = cleaned.split("/")
    if len(parts) != 2 or any(
        not _SAFE_SEGMENT_RE.fullmatch(p) or p in (".", "..") or ".." in p for p in parts
    ):
        raise ValueError(f"Invalid {flag_name} {value!r}; expected 'owner/name' without traversal or shell chars.")
    return cleaned


def patch_grpo_yaml_text(
    src: str,
    *,
    vllm_url: str,
    model_id: str,
    require_whitecircle_configured: bool = False,
) -> str:
    """Rewrite ``rollout_server_configs`` and ``model_name_or_path`` in a Halo GRPO YAML, failing loud on mismatch."""
    server_block = f'rollout_server_configs:\n- url: "{vllm_url}"\n  group_port: 51216\n'
    patched, n_srv = re.subn(
        r"(?m)^rollout_server_configs:\n(?:[ -].*\n)+",
        lambda _: server_block,
        src,
        count=1,
    )
    if n_srv != 1:
        raise RuntimeError(f"Failed to patch rollout_server_configs (matches={n_srv})")

    model_line = f"model_name_or_path: {model_id}"
    patched, n_mod = re.subn(
        r"(?m)^model_name_or_path:\s*\S+",
        lambda _: model_line,
        patched,
        count=1,
    )
    if n_mod != 1:
        raise RuntimeError(f"Failed to patch model_name_or_path (matches={n_mod})")

    if require_whitecircle_configured or "source: whitecircle" in patched:
        if "REPLACE_WITH_WHITECIRCLE_ENV_ID" in patched:
            raise RuntimeError(
                "White Circle mode refuses placeholder REPLACE_WITH_WHITECIRCLE_ENV_ID in GRPO config."
            )
        if re.search(r"(?m)^\s*policies:\s*\[\s*\]\s*$", patched):
            raise RuntimeError("White Circle mode requires non-empty `policies:` list in GRPO config.")

    return patched


def patch_grpo_yaml_file(
    src_path: str | Path,
    dst_path: str | Path,
    *,
    vllm_url: str,
    model_id: str,
    require_whitecircle_configured: bool = False,
) -> Path:
    """Read ``src_path``, patch server URL & model ID, and write ``dst_path``."""
    src = Path(src_path).read_text(encoding="utf-8")
    patched = patch_grpo_yaml_text(
        src,
        vllm_url=vllm_url,
        model_id=model_id,
        require_whitecircle_configured=require_whitecircle_configured,
    )
    out = Path(dst_path)
    out.write_text(patched, encoding="utf-8")
    return out


def build_bucket_sync_commands(
    *,
    hf_cli: str,
    bucket: str,
    code_prefix: str = DEFAULT_CODE_PREFIX,
) -> list[list[str]]:
    """Build deterministic ``hf buckets sync`` commands to stage OpenClinician code + Gemma 4 template."""
    safe_bucket = _validate_repo_or_bucket_id(bucket, flag_name="--bucket")
    prefix = _validate_safe_relpath(code_prefix, flag_name="--code-prefix")
    return [
        [
            hf_cli,
            "buckets",
            "sync",
            "./projects/clinician_agent",
            f"hf://buckets/{safe_bucket}/{prefix}/projects/clinician_agent",
            "--delete",
            "--exclude",
            "__pycache__/*",
            "--exclude",
            "*.pyc",
            "--exclude",
            ".pytest_cache/*",
        ],
        [
            hf_cli,
            "buckets",
            "sync",
            "./jinja-templates",
            f"hf://buckets/{safe_bucket}/{prefix}/jinja-templates",
        ],
    ]


def _is_likely_dense_gemma4(model_id: str) -> bool:
    """Return True when a Gemma 4 / MedGemma 2 repo name explicitly denotes a dense variant (E2B, E4B, 31B)."""
    low = model_id.lower()
    return bool(re.search(r"(?:^|[-_/])(e2b|e4b|31b)(?:$|[-_/.])", low))


def build_hf_grpo_commands(
    *,
    hf_cli: str,
    network_group: str,
    model: str,
    config_relpath: str,
    bucket: str,
    output_subdir: str,
    hub_model_id: str = "",
    timeout: str = "3h",
    use_whitecircle: bool = False,
    code_prefix: str = DEFAULT_CODE_PREFIX,
    trainer_flavor: str = "h200x2",
    moe_model: bool = True,
) -> tuple[list[str], list[str]]:
    """Build exact ``hf jobs run`` CLI argv lists for ``(vllm_server_cmd, trainer_cmd)``.

    Both containers mount ONLY the remote HF Bucket (``hf://buckets/<bucket>``) — zero local bind mounts.
    """
    if trainer_flavor not in ("h200", "h200x2"):
        raise ValueError(f"Unsupported trainer_flavor {trainer_flavor!r}; expected 'h200' or 'h200x2'.")
    safe_bucket = _validate_repo_or_bucket_id(bucket, flag_name="--bucket")
    safe_out = _validate_safe_relpath(output_subdir, flag_name="--output-subdir")
    safe_prefix = _validate_safe_relpath(code_prefix, flag_name="--code-prefix")
    safe_cfg = _validate_safe_relpath(config_relpath, flag_name="--config")
    safe_model = model.strip()
    if not safe_model or any(ch.isspace() for ch in safe_model):
        raise ValueError(f"Invalid --model {model!r}; must be non-empty without whitespace.")
    safe_hub = _validate_repo_or_bucket_id(hub_model_id, flag_name="--hub-model-id") if hub_model_id.strip() else ""

    code_root = f"/outputs/{safe_prefix}"
    chat_template_in_bucket = f"{code_root}/jinja-templates/gemma4/gemma4-reasoning-effort.jinja"
    nproc = 1 if trainer_flavor == "h200" else 2
    ray_cpus = 16 if trainer_flavor == "h200" else 32

    vllm_cmd = [
        hf_cli,
        "jobs",
        "run",
        "--detach",
        "--name",
        f"{network_group}-vllm",
        "--flavor",
        "h200",
        "--timeout",
        timeout,
        "--network-group",
        network_group,
        "--network-alias",
        "vllm",
        "-e",
        "VLLM_SERVER_DEV_MODE=1",
        "-e",
        "VLLM_ENFORCE_STRICT_TOOL_CALLING=0",
        "-e",
        "HF_HOME=/tmp/hf",
        "--secrets",
        "HF_TOKEN",
        "-v",
        f"hf://buckets/{safe_bucket}:/outputs:ro",
        VLLM_IMAGE,
        "--",
        "vllm",
        "serve",
        safe_model,
        "--port",
        "8000",
        "--dtype",
        "auto",
    ]
    if moe_model:
        vllm_cmd.extend(["--moe-backend", "triton"])
    vllm_cmd.extend(
        [
            "--gpu-memory-utilization",
            "0.85",
            "--max-model-len",
            "36864",
            "--weight-transfer-config",
            '{"backend":"nccl"}',
            "--return-tokens-as-token-ids",
            "--logprobs-mode",
            "processed_logprobs",
            "--enable-prefix-caching",
            "--enable-auto-tool-choice",
            "--tool-call-parser",
            "gemma4",
            "--reasoning-parser",
            "gemma4",
            "--chat-template",
            chat_template_in_bucket,
        ]
    )

    hub_flags = ""
    if safe_hub:
        hub_flags = f" \\\n  --push_to_hub=true \\\n  --hub_model_id={shlex.quote(safe_hub)}"

    require_wc_literal = "True" if use_whitecircle else "False"
    wc_install_step = (
        'python3 -c "import whitecircle" 2>/dev/null || pip install --no-cache-dir "whitecircle>=0.1.0,<0.2.0"\n'
        if use_whitecircle
        else ""
    )
    q_code_root = shlex.quote(code_root)
    q_cfg_path = shlex.quote(f"{code_root}/{safe_cfg}")
    q_model = shlex.quote(safe_model)
    q_launcher = shlex.quote(f"{code_root}/projects/clinician_agent/scripts/launch_env_grpo.py")
    q_output_dir = shlex.quote(f"/outputs/checkpoints/{safe_out}")
    trainer_script = f"""set -euo pipefail
export PYTHONPATH={q_code_root}":/workspace:${{PYTHONPATH:-}}"
export VLLM_URL="http://${{HF_NETWORK_GROUP_PREFIX:-}}vllm:8000"
export OPENCLINICIAN_CFG={q_cfg_path}
export OPENCLINICIAN_MODEL={q_model}
{wc_install_step}echo "[trainer] Starting shared local Ray head ({ray_cpus} CPUs, 2GB object store)..."
ray start --head --num-cpus={ray_cpus} --object-store-memory=2147483648 --include-dashboard=false
echo "[trainer] Waiting for vLLM server at ${{VLLM_URL}}/health ..."
READY=0
for i in $(seq 1 300); do
  if python3 -c "import os, urllib.request; urllib.request.urlopen(os.environ['VLLM_URL'] + '/health', timeout=2)" 2>/dev/null; then
    READY=1
    echo "[trainer] vLLM ready at ${{VLLM_URL}} after $((i*2))s"
    break
  fi
  sleep 2
done
if [ "$READY" -ne 1 ]; then
  echo "ERROR: vLLM at ${{VLLM_URL}} did not become ready within 600s"
  exit 1
fi
python3 -c "import os; from projects.clinician_agent.scripts.hf_jobs_grpo import patch_grpo_yaml_file; patch_grpo_yaml_file(os.environ['OPENCLINICIAN_CFG'], '/tmp/grpo_hf.yaml', vllm_url=os.environ['VLLM_URL'], model_id=os.environ['OPENCLINICIAN_MODEL'], require_whitecircle_configured={require_wc_literal}); print('Patched /tmp/grpo_hf.yaml ->', os.environ['VLLM_URL'], flush=True)"
torchrun --nproc_per_node={nproc} {q_launcher} \\
  /tmp/grpo_hf.yaml \\
  --output_dir={q_output_dir}{hub_flags} \\
  --report_to=none
"""

    trainer_cmd = [
        hf_cli,
        "jobs",
        "run",
        "--detach",
        "--name",
        f"{network_group}-trainer",
        "--flavor",
        trainer_flavor,
        "--timeout",
        timeout,
        "--network-group",
        network_group,
        "-e",
        "HALO_IN_CONTAINER=1",
        "-e",
        "PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True",
        "-e",
        "DIST_NCCL_TIMEOUT_MINUTES=60",
        "-e",
        "HF_HOME=/tmp/hf",
        "-e",
        "TMPDIR=/tmp",
        "-e",
        "PYTHONDONTWRITEBYTECODE=1",
        "--secrets",
        "HF_TOKEN",
    ]
    if use_whitecircle:
        trainer_cmd.extend(["--secrets", "WHITECIRCLE_API_KEY"])

    trainer_cmd.extend(
        [
            "-v",
            f"hf://buckets/{safe_bucket}:/outputs",
            TRAIN_IMAGE,
            "--",
            "bash",
            "-lc",
            trainer_script,
        ]
    )
    return vllm_cmd, trainer_cmd


def main() -> int:
    parser = argparse.ArgumentParser(description="Launch 2-container Async Env-GRPO on HF Jobs Network Groups.")
    parser.add_argument("--mode", choices=["env-only", "whitecircle"], default="env-only")
    parser.add_argument(
        "--config",
        default="",
        help="Optional repo-relative Halo GRPO YAML path (defaults to mode preset if omitted).",
    )
    parser.add_argument("--network-group", default="openclinician-grpo")
    parser.add_argument(
        "--model",
        default="",
        help="Model ID to serve/train (defaults to model_name_or_path in the selected GRPO YAML).",
    )
    parser.add_argument("--bucket", default="mehularora2399/openclinician-halo-runs")
    parser.add_argument("--code-prefix", default=DEFAULT_CODE_PREFIX)
    parser.add_argument("--output-subdir", default="env-grpo-gemma4-26b-rlzero-lora")
    parser.add_argument("--hub-model-id", default="mehularora2399/openclinician-gemma4-26b-rl-lora")
    parser.add_argument("--timeout", default="3h")
    parser.add_argument("--trainer-flavor", choices=["h200", "h200x2"], default="h200x2")
    parser.add_argument(
        "--architecture",
        choices=["auto", "moe", "dense"],
        default="auto",
        help="Model architecture for vLLM flags ('auto' omits --moe-backend triton for dense E2B/E4B/31B models).",
    )
    parser.add_argument("--hf-cli", default=shutil.which("hf") or "hf")
    parser.add_argument("--skip-sync", action="store_true")
    parser.add_argument("--trainer-only", action="store_true", help="Attach a new trainer to an already-running vLLM server in the same network group.")
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()

    cfg = (
        args.config.strip()
        if args.config.strip()
        else (
            "projects/clinician_agent/configs/env_grpo_gemma4_26b_lora_hfjobs_envonly.yaml"
            if args.mode == "env-only"
            else "projects/clinician_agent/configs/env_grpo_gemma4_26b_lora.yaml"
        )
    )
    cfg_rel = Path(cfg)
    if cfg_rel.is_absolute() or ".." in cfg_rel.parts or not cfg.startswith("projects/clinician_agent/"):
        raise SystemExit(
            f"Error: --config must be a repo-relative path under projects/clinician_agent/, got: {cfg!r}"
        )
    if not cfg_rel.is_file():
        raise SystemExit(f"Error: GRPO config file not found: {cfg}")
    cfg_text = cfg_rel.read_text(encoding="utf-8")

    model_id = args.model.strip()
    if not model_id:
        m_model = re.search(r"(?m)^model_name_or_path:\s*(\S+)", cfg_text)
        model_id = m_model.group(1).strip() if m_model else "google/gemma-4-26B-A4B-it"

    if args.architecture == "dense":
        moe_model = False
    elif args.architecture == "moe":
        moe_model = True
    else:
        moe_model = not _is_likely_dense_gemma4(model_id)

    use_whitecircle = (args.mode == "whitecircle") or bool(
        re.search(r"(?m)^\s*-\s*source:\s*whitecircle\b", cfg_text)
    )

    if use_whitecircle:
        if not os.environ.get("WHITECIRCLE_API_KEY"):
            raise SystemExit("Error: WHITECIRCLE_API_KEY must be set in environment for White Circle GRPO configs.")
        # Validate locally before spending GPU dollars!
        patch_grpo_yaml_text(
            cfg_text,
            vllm_url="http://preflight-vllm:8000",
            model_id=model_id,
            require_whitecircle_configured=True,
        )

    sync_cmds = build_bucket_sync_commands(
        hf_cli=args.hf_cli,
        bucket=args.bucket,
        code_prefix=args.code_prefix,
    )
    vllm_cmd, trainer_cmd = build_hf_grpo_commands(
        hf_cli=args.hf_cli,
        network_group=args.network_group,
        model=model_id,
        config_relpath=cfg,
        bucket=args.bucket,
        output_subdir=args.output_subdir,
        hub_model_id=args.hub_model_id,
        timeout=args.timeout,
        use_whitecircle=use_whitecircle,
        code_prefix=args.code_prefix,
        trainer_flavor=args.trainer_flavor,
        moe_model=moe_model,
    )
    if args.dry_run:
        for sc in sync_cmds:
            print("SYNC CMD:", " ".join(sc))
        if not args.trainer_only:
            print("VLLM CMD:", " ".join(vllm_cmd[:24]), "...")
        print("TRAINER CMD:", " ".join(trainer_cmd[:24]), "...")
        return 0

    if not args.skip_sync:
        for sc in sync_cmds:
            subprocess.run(sc, check=True)
    if not args.trainer_only:
        subprocess.run(vllm_cmd, check=True)
    subprocess.run(trainer_cmd, check=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
