"""Modal deployment script for OpenClinician Stage 1 LoRA SFT, LoRA merge, and token-free evaluation.

Verified against Halo 1.3.0 ``human-docs/modal.md`` and ``docker-compose.vllm.yml``:
- Uses pinned ``public.ecr.aws/whitecircle/halo:hopper-1.3.0`` (H200) for SFT & LoRA merging.
- Uses pinned ``public.ecr.aws/whitecircle/halo:vllm-0.32.0-1.3.0`` for Gemma 4 vLLM evaluation (preserving
  container ``PYTHONPATH`` so ``/opt/nccl_compat`` and ``sitecustomize`` patches remain intact).
- Note: Per Halo ``human-docs/modal.md#online-and-environmental-grpo``, Stage 2 Environmental GRPO
  requires a separate vLLM rollout container alongside the Halo trainer container (run on a 4x H200
  Docker host or Hugging Face Jobs network group). Modal runs Stage 1 SFT, LoRA merge, and fast eval.

Usage:
    modal secret create huggingface-secret HF_TOKEN=hf_...
    modal run projects/clinician_agent/scripts/modal_train.py::train_stage1_sft --dataset-id <org/ds>
    modal run projects/clinician_agent/scripts/modal_train.py::merge_lora_adapter \\
        --adapter-subdir sft-gemma4-26b-a4b-clinician-lora --output-subdir merged-sft-gemma4-26b-a4b
    modal run projects/clinician_agent/scripts/modal_train.py::run_token_free_eval \\
        --model google/gemma-4-26B-A4B-it
"""

from __future__ import annotations

import os
import subprocess
import tempfile
import time
from pathlib import Path

try:
    import modal
except ImportError:  # Allow CPU syntax/import validation outside Modal CLI environments.
    modal = None  # type: ignore[assignment]

_HERE = Path(__file__).resolve()
REPO_ROOT = _HERE.parents[3] if len(_HERE.parents) > 3 else Path("/workspace")
HALO_HOPPER_IMAGE = "public.ecr.aws/whitecircle/halo:hopper-1.3.0"
VLLM_GEMMA4_IMAGE = "public.ecr.aws/whitecircle/halo:vllm-0.32.0-1.3.0"
PLACEHOLDER_DATASET_ID = "your-hf-org/openclinician-sft-v1"


def validate_dataset_id(dataset_id: str) -> str:
    cleaned = dataset_id.strip()
    if not cleaned or cleaned == PLACEHOLDER_DATASET_ID or cleaned.startswith("your-hf-org/"):
        raise ValueError(
            "Pass a real HuggingFace dataset repo ID via --dataset-id (cannot launch with placeholder "
            f"{PLACEHOLDER_DATASET_ID!r})."
        )
    return cleaned


def build_merge_command(adapter_path: Path, out_path: Path, *, streaming: bool = False) -> list[str]:
    """Build Halo 1.3.0 ``merge_peft_adapters.py`` CLI args respecting streaming/in-memory mutual exclusion.

    Per ``halo/checkpoint/tools/adapter_merge.py``, ``--streaming`` folds shard by shard without loading
    a model and refuses ``--device_map`` (and ignores ``--dtype``).
    """
    cmd = [
        "python3",
        "scripts/after_training/merge_peft_adapters.py",
        "--adapter_dir",
        str(adapter_path),
        "--output_dir",
        str(out_path),
    ]
    if streaming:
        cmd.append("--streaming")
    else:
        cmd.extend(["--dtype", "bfloat16", "--device_map", "auto"])
    return cmd


def _subprocess_env_with_workspace() -> dict[str, str]:
    env = dict(os.environ)
    existing = env.get("PYTHONPATH", "")
    env["PYTHONPATH"] = f"/workspace:{existing}" if existing else "/workspace"
    return env


def _resolve_volume_subpath(root: Path, relpath: str, *, flag_name: str) -> Path:
    raw = relpath.strip()
    if not raw or raw.startswith("/") or Path(raw).is_absolute():
        raise ValueError(f"Invalid relative volume path for {flag_name}: {relpath!r}")
    rel = Path(raw)
    if ".." in rel.parts:
        raise ValueError(f"Path traversal not allowed for {flag_name}: {relpath!r}")
    resolved = (root / rel).resolve()
    root_resolved = root.resolve()
    if root_resolved not in resolved.parents:
        raise ValueError(f"Path must resolve strictly inside {root_resolved} for {flag_name}: {relpath!r}")
    return resolved


def build_hf_eval_command(
    model: str,
    out_dir: Path,
    *,
    suite: str = "openclinician",
    seeds: str = "42",
    temperature: float = 0.0,
    max_tokens: int = 4608,
    thinking_token_budget: int = 3072,
    eval_count: int | None = None,
    nota_limit: int | None = None,
    gsm8k_limit: int | None = None,
    adapter: str | None = None,
) -> list[str]:
    """Build exact self-contained ``--backend hf`` judge evaluation command for ``halo:hopper-1.3.0``."""
    cmd = [
        "python3",
        "-m",
        "projects.clinician_agent.eval.run_eval",
        "--backend",
        "hf",
        "--suite",
        suite,
        "--model",
        model,
        "--seeds",
        seeds,
        "--temperature",
        str(temperature),
        "--max-tokens",
        str(max_tokens),
        "--thinking-token-budget",
        str(thinking_token_budget),
        "--output-dir",
        str(out_dir),
    ]
    if adapter:
        cmd.extend(["--adapter", adapter])
    if eval_count is not None and eval_count > 0:
        cmd.extend(["--eval-count", str(eval_count)])
    if nota_limit is not None and nota_limit > 0:
        cmd.extend(["--nota-limit", str(nota_limit)])
    if gsm8k_limit is not None and gsm8k_limit > 0:
        cmd.extend(["--gsm8k-limit", str(gsm8k_limit)])
    return cmd


if modal is not None:
    app = modal.App("openclinician-gemma4-halo130")

    halo_image = (
        modal.Image.from_registry(HALO_HOPPER_IMAGE)
        .entrypoint([])
        .run_commands("pip install --upgrade 'typing_extensions>=4.14' 'aiohttp>=3.12' 'whitehalo==1.3.0'")
        .env(
            {
                "PYTHONPATH": "/workspace",
                "HALO_IN_CONTAINER": "1",
                "CUDA_DEVICE_MAX_CONNECTIONS": "1",
                "PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True",
                "HF_HOME": "/mnt/halo/hf",
                "HF_DATASETS_CACHE": "/mnt/halo/hf/datasets",
                "TMPDIR": "/mnt/halo/tmp",
                "HALO_DATA_ROOT": "/mnt/halo",
            }
        )
        .add_local_dir(
            str(REPO_ROOT / "projects" / "clinician_agent"),
            remote_path="/workspace/projects/clinician_agent",
        )
    )

    # IMPORTANT: Do NOT set container-wide PYTHONPATH on halo:vllm-0.32.0 (preserves /opt/nccl_compat
    # and sitecustomize patches per Halo agent-docs/infrastructure/rollout-servers.md).
    eval_image = (
        modal.Image.from_registry(
            VLLM_GEMMA4_IMAGE,
            setup_dockerfile_commands=[
                'RUN command -v python >/dev/null 2>&1 || ln -sf "$(command -v python3)" /usr/local/bin/python',
                "RUN uv pip install --system grpclib protobuf synchronicity cbor2 cloudpickle certifi || pip install --no-cache-dir grpclib protobuf synchronicity cbor2 cloudpickle certifi",
            ],
        )
        .entrypoint([])
        .env(
            {
                "HF_HOME": "/mnt/halo/hf",
                "HF_DATASETS_CACHE": "/mnt/halo/hf/datasets",
            }
        )
        .add_local_dir(
            str(REPO_ROOT / "projects" / "clinician_agent"),
            remote_path="/workspace/projects/clinician_agent",
        )
        .add_local_file(
            str(REPO_ROOT / "jinja-templates" / "gemma4" / "gemma4-reasoning-effort.jinja"),
            remote_path="/workspace/jinja-templates/gemma4/gemma4-reasoning-effort.jinja",
        )
    )

    volume = modal.Volume.from_name("openclinician-halo-runs", create_if_missing=True, version=2)

    @app.function(
        image=halo_image,
        gpu="H200:2",
        volumes={"/mnt/halo": volume},
        secrets=[modal.Secret.from_name("huggingface-secret")],
        timeout=6 * 3600,
    )
    def train_stage1_sft(
        dataset_id: str,
        output_subdir: str = "sft-gemma4-26b-a4b-clinician-lora",
        hub_model_id: str = "",
    ) -> int:
        resolved_dataset = validate_dataset_id(dataset_id)
        for subdir in ("hf", "hf/datasets", "tmp", "checkpoints", "datasets"):
            (Path("/mnt/halo") / subdir).mkdir(parents=True, exist_ok=True)

        os.chdir("/workspace")
        cfg_path = Path("/workspace/projects/clinician_agent/configs/sft_gemma4_26b_lora.yaml")
        out_dir = str(
            _resolve_volume_subpath(
                Path("/mnt/halo/checkpoints"),
                output_subdir,
                flag_name="--output-subdir",
            )
        )

        # Override YAML dataset via a temporary copy because Halo disallows CLI dataset overrides.
        import re

        patched = Path("/tmp/sft_modal.yaml")
        text = cfg_path.read_text(encoding="utf-8")
        updated, n_sub = re.subn(
            r"(?m)^(dataset:\s*\n-\s+)\S+",
            rf"\g<1>{resolved_dataset}",
            text,
            count=1,
        )
        if n_sub != 1:
            raise RuntimeError(f"Could not patch `dataset:` entry in {cfg_path}")
        patched.write_text(updated, encoding="utf-8")

        cmd = [
            "torchrun",
            "--nproc_per_node=2",
            "scripts/training/sft.py",
            str(patched),
            f"--output_dir={out_dir}",
            "--report_to=none",
        ]
        if hub_model_id:
            cmd.extend(["--push_to_hub=true", f"--hub_model_id={hub_model_id}"])

        rc = subprocess.run(cmd, check=False).returncode
        volume.commit()
        if rc != 0:
            raise RuntimeError(f"Stage 1 SFT failed with exit code {rc}")
        return rc

    @app.function(
        image=halo_image,
        gpu="H200",
        volumes={"/mnt/halo": volume},
        secrets=[modal.Secret.from_name("huggingface-secret")],
        timeout=2 * 3600,
    )
    def merge_lora_adapter(
        adapter_subdir: str = "",
        output_subdir: str = "merged-rl-gemma4-26b",
        adapter_repo_id: str = "",
        adapter_subfolder: str = "",
        adapter_bucket_uri: str = "",
        streaming: bool = False,
        hub_model_id: str = "",
        private_hub: bool = True,
    ) -> str:
        """Merge a PEFT LoRA adapter using Halo 1.3.0's official ``merge_peft_adapters.py``.

        Supports a Modal volume checkpoint (``adapter_subdir``), a Hugging Face Hub adapter repo
        (``adapter_repo_id`` + optional ``adapter_subfolder``), or an HF Bucket checkpoint URI
        (``adapter_bucket_uri``), keeping Gemma 4's multimodal processor, ``generation_config.json``,
        persistent buffers, and adapter-key verification intact.
        """
        os.chdir("/workspace")
        for subdir in ("hf", "hf/datasets", "tmp", "checkpoints", "artifacts"):
            (Path("/mnt/halo") / subdir).mkdir(parents=True, exist_ok=True)
        out_path = _resolve_volume_subpath(
            Path("/mnt/halo/checkpoints"),
            output_subdir,
            flag_name="--output-subdir",
        )
        out_path.mkdir(parents=True, exist_ok=True)

        provided_sources = [
            name
            for name, val in (
                ("--adapter-bucket-uri", adapter_bucket_uri.strip()),
                ("--adapter-repo-id", adapter_repo_id.strip()),
                ("--adapter-subdir", adapter_subdir.strip()),
            )
            if val
        ]
        if len(provided_sources) != 1:
            raise ValueError(
                "Provide exactly one of --adapter-subdir (volume path), --adapter-repo-id (HF Hub repo), "
                f"or --adapter-bucket-uri (hf://buckets/... URI); got {provided_sources}."
            )

        with tempfile.TemporaryDirectory(prefix="oc_adapter_") as tmp_dir:
            tmp_path = Path(tmp_dir)
            if adapter_bucket_uri.strip():
                uri = adapter_bucket_uri.strip()
                sync_rc = subprocess.run(
                    ["hf", "buckets", "sync", uri, str(tmp_path)],
                    check=False,
                ).returncode
                if sync_rc != 0:
                    raise RuntimeError(f"hf buckets sync failed ({sync_rc}) for {uri}")
                adapter_path = tmp_path
            elif adapter_repo_id.strip():
                from huggingface_hub import snapshot_download

                sub = adapter_subfolder.strip().strip("/")
                allow_patterns = [f"{sub}/*"] if sub else None
                snapshot_download(
                    repo_id=adapter_repo_id.strip(),
                    local_dir=str(tmp_path),
                    allow_patterns=allow_patterns,
                )
                adapter_path = tmp_path / sub if sub else tmp_path
                if not adapter_path.exists():
                    raise FileNotFoundError(f"Adapter subfolder not found after download: {adapter_path}")
            else:
                adapter_path = _resolve_volume_subpath(
                    Path("/mnt/halo/checkpoints"),
                    adapter_subdir,
                    flag_name="--adapter-subdir",
                )
                if not adapter_path.exists():
                    raise FileNotFoundError(f"LoRA adapter directory not found on volume: {adapter_path}")

            cmd = build_merge_command(adapter_path, out_path, streaming=streaming)
            rc = subprocess.run(cmd, check=False).returncode
            volume.commit()
            if rc != 0:
                raise RuntimeError(f"Halo merge_peft_adapters.py failed with exit code {rc}")

        if hub_model_id:
            from huggingface_hub import HfApi

            api = HfApi()
            api.create_repo(repo_id=hub_model_id, repo_type="model", private=private_hub, exist_ok=True)
            api.upload_folder(folder_path=str(out_path), repo_id=hub_model_id, repo_type="model")
        return str(out_path)

    def _start_gemma4_vllm_server(model: str) -> subprocess.Popen[bytes]:
        vllm_env = dict(os.environ)
        vllm_env["VLLM_ENFORCE_STRICT_TOOL_CALLING"] = "0"
        return subprocess.Popen(
            [
                "vllm",
                "serve",
                model,
                "--port",
                "8000",
                "--dtype",
                "auto",
                "--moe-backend",
                "triton",
                "--enable-prefix-caching",
                "--enable-auto-tool-choice",
                "--tool-call-parser",
                "gemma4",
                "--reasoning-parser",
                "gemma4",
                "--chat-template",
                "/workspace/jinja-templates/gemma4/gemma4-reasoning-effort.jinja",
                "--max-model-len",
                "36864",
                "--gpu-memory-utilization",
                "0.85",
            ],
            env=vllm_env,
        )

    def _wait_vllm_ready(server: subprocess.Popen[bytes], *, timeout_s: int = 600) -> None:
        import urllib.request

        deadline = time.monotonic() + timeout_s
        while time.monotonic() < deadline:
            exit_code = server.poll()
            if exit_code is not None:
                raise RuntimeError(f"vLLM server exited prematurely with code {exit_code}")
            try:
                with urllib.request.urlopen("http://127.0.0.1:8000/health", timeout=2) as resp:
                    if resp.status == 200:
                        return
            except Exception:
                time.sleep(2)
        raise RuntimeError(f"vLLM server failed to become ready within {timeout_s}s.")

    def _stop_vllm_server(server: subprocess.Popen[bytes]) -> None:
        server.terminate()
        try:
            server.wait(timeout=30)
        except subprocess.TimeoutExpired:
            server.kill()
            server.wait(timeout=10)

    @app.function(
        image=eval_image,
        gpu="H200",
        volumes={"/mnt/halo": volume},
        secrets=[modal.Secret.from_name("huggingface-secret")],
        timeout=2 * 3600,
    )
    def run_token_free_eval(
        model: str = "google/gemma-4-26B-A4B-it",
        suite: str = "core",
        seeds: str = "42",
        temperature: float = 0.0,
        concurrency: int = 64,
        max_tokens: int = 4608,
        thinking_token_budget: int = 3072,
        eval_jsonl_relpath: str = "",
        output_subdir: str = "eval-base",
    ) -> str:
        valid_suites = ("openclinician", "core", "companion", "all-token-free", "medcalc")
        if suite not in valid_suites:
            raise ValueError(f"Unsupported suite {suite!r}; expected one of {valid_suites}")
        if eval_jsonl_relpath.strip() and suite not in ("openclinician", "core", "all-token-free"):
            raise ValueError(
                f"--eval-jsonl-relpath is only consumed by openclinician/core/all-token-free suites, got suite={suite!r}"
            )
        os.chdir("/workspace")
        for subdir in ("hf", "hf/datasets", "tmp", "checkpoints", "artifacts"):
            (Path("/mnt/halo") / subdir).mkdir(parents=True, exist_ok=True)
        out_dir = _resolve_volume_subpath(
            Path("/mnt/halo/artifacts"),
            output_subdir,
            flag_name="--output-subdir",
        )
        out_dir.mkdir(parents=True, exist_ok=True)

        cmd = [
            "python3",
            "-m",
            "projects.clinician_agent.eval.run_eval",
            "--backend",
            "openai",
            "--suite",
            suite,
            "--base-url",
            "http://127.0.0.1:8000/v1",
            "--model",
            model,
            "--seeds",
            seeds,
            "--temperature",
            str(temperature),
            "--max-tokens",
            str(max_tokens),
            "--thinking-token-budget",
            str(thinking_token_budget),
            "--concurrency",
            str(concurrency),
            "--output-dir",
            str(out_dir),
        ]
        if eval_jsonl_relpath.strip():
            eval_path = _resolve_volume_subpath(
                Path("/mnt/halo"),
                eval_jsonl_relpath,
                flag_name="--eval-jsonl-relpath",
            )
            if not eval_path.is_file():
                raise FileNotFoundError(f"Eval JSONL not found on Modal volume: {eval_path}")
            cmd.extend(["--eval-jsonl", str(eval_path)])

        server = _start_gemma4_vllm_server(model)
        try:
            _wait_vllm_ready(server, timeout_s=600)
            rc = subprocess.run(
                cmd,
                env=_subprocess_env_with_workspace(),
                check=False,
            ).returncode
            volume.commit()
            if rc != 0:
                raise RuntimeError(f"Evaluation failed with exit code {rc}")
            summary_path = out_dir / f"eval_{suite}_summary.json"
            return summary_path.read_text(encoding="utf-8") if summary_path.exists() else ""
        finally:
            _stop_vllm_server(server)

    @app.function(
        image=eval_image,
        gpu="H200",
        volumes={"/mnt/halo": volume},
        secrets=[
            modal.Secret.from_name("huggingface-secret"),
            modal.Secret.from_name("openclinician-judge-secret"),
        ],
        timeout=2 * 3600,
    )
    def run_healthbench_eval(
        model: str = "google/gemma-4-26B-A4B-it",
        suite: str = "healthbench_pro",
        judge_base_url: str = "https://inference.baseten.co/v1",
        judge_model: str = "deepseek-ai/DeepSeek-V4-Pro-0813",
        seed: int = 42,
        concurrency: int = 16,
        max_tokens: int = 4608,
        thinking_token_budget: int = 3072,
        judge_max_tokens: int = 4096,
        limit: int = 0,
        output_subdir: str = "healthbench-base",
    ) -> str:
        """Run extended HealthBench-Professional / HealthBench-Hard evaluation on Modal H200.

        Kept strictly separate from ``run_token_free_eval`` (requires ``openclinician-judge-secret``
        holding ``BASETEN_API_KEY`` / ``OPENROUTER_API_KEY`` / ``NEBIUS_API_KEY``).
        """
        os.chdir("/workspace")
        for subdir in ("hf", "hf/datasets", "tmp", "checkpoints", "artifacts"):
            (Path("/mnt/halo") / subdir).mkdir(parents=True, exist_ok=True)
        out_dir = _resolve_volume_subpath(
            Path("/mnt/halo/artifacts"),
            output_subdir,
            flag_name="--output-subdir",
        )
        out_dir.mkdir(parents=True, exist_ok=True)
        out_json = out_dir / f"{suite}_summary.json"

        server = _start_gemma4_vllm_server(model)
        try:
            _wait_vllm_ready(server, timeout_s=600)
            cmd = [
                "python3",
                "-m",
                "projects.clinician_agent.eval.eval_healthbench_pro",
                "--suite",
                suite,
                "--base-url",
                "http://127.0.0.1:8000/v1",
                "--model",
                model,
                "--judge-base-url",
                judge_base_url,
                "--judge-model",
                judge_model,
                "--max-tokens",
                str(max_tokens),
                "--thinking-token-budget",
                str(thinking_token_budget),
                "--judge-max-tokens",
                str(judge_max_tokens),
                "--seed",
                str(seed),
                "--concurrency",
                str(concurrency),
                "--output-json",
                str(out_json),
            ]
            if limit > 0:
                cmd.extend(["--limit", str(limit)])
            rc = subprocess.run(
                cmd,
                env=_subprocess_env_with_workspace(),
                check=False,
            ).returncode
            volume.commit()
            if rc != 0:
                raise RuntimeError(f"HealthBench evaluation failed with exit code {rc}")
            return out_json.read_text(encoding="utf-8") if out_json.exists() else ""
        finally:
            _stop_vllm_server(server)

    @app.function(
        image=halo_image,
        cpu=4.0,
        memory=8192,
        volumes={"/mnt/halo": volume},
        secrets=[modal.Secret.from_name("huggingface-secret")],
        timeout=3600,
    )
    def push_volume_checkpoint_to_hub(
        checkpoint_subdir: str,
        hub_model_id: str,
        private_hub: bool = True,
    ) -> str:
        """Upload an already-merged checkpoint directory from the Modal Volume to HF Hub (CPU-only)."""
        from huggingface_hub import HfApi

        if not hub_model_id.strip():
            raise ValueError("--hub-model-id must be non-empty.")
        ckpt_path = _resolve_volume_subpath(
            Path("/mnt/halo/checkpoints"),
            checkpoint_subdir,
            flag_name="--checkpoint-subdir",
        )
        if not ckpt_path.is_dir():
            raise FileNotFoundError(f"Checkpoint directory not found on Modal volume: {ckpt_path}")
        if not (ckpt_path / "config.json").is_file():
            raise FileNotFoundError(f"Checkpoint directory missing config.json: {ckpt_path}")
        if not any(ckpt_path.glob("*.safetensors")):
            raise FileNotFoundError(f"Checkpoint directory has no .safetensors shards: {ckpt_path}")

        api = HfApi()
        repo_url = api.create_repo(
            repo_id=hub_model_id.strip(),
            repo_type="model",
            private=private_hub,
            exist_ok=True,
        )
        api.upload_folder(
            folder_path=str(ckpt_path),
            repo_id=hub_model_id.strip(),
            repo_type="model",
        )
        return str(repo_url)

    @app.function(
        image=eval_image,
        gpu="H200",
        volumes={"/mnt/halo": volume},
        secrets=[modal.Secret.from_name("huggingface-secret")],
        timeout=2 * 3600,
    )
    def run_hard_mining_rollouts(
        model: str,
        dataset_volume_relpath: str,
        output_subdir: str = "hard-mining-stage2a",
        seeds: str = "42",
        temperature: float = 0.0,
        concurrency: int = 64,
        max_tokens: int = 4608,
        thinking_token_budget: int = 3072,
    ) -> str:
        """Run Stage-2a interactive inference over a training encounter pool to generate traces for MedPsy 1:2 hard mining."""
        os.chdir("/workspace")
        for subdir in ("hf", "hf/datasets", "tmp", "checkpoints", "artifacts", "datasets"):
            (Path("/mnt/halo") / subdir).mkdir(parents=True, exist_ok=True)
        dataset_path = _resolve_volume_subpath(
            Path("/mnt/halo"),
            dataset_volume_relpath,
            flag_name="--dataset-volume-relpath",
        )
        if not dataset_path.is_file():
            raise FileNotFoundError(f"Training pool JSONL not found on Modal volume: {dataset_path}")

        out_dir = _resolve_volume_subpath(
            Path("/mnt/halo/artifacts"),
            output_subdir,
            flag_name="--output-subdir",
        )
        out_dir.mkdir(parents=True, exist_ok=True)
        out_json = out_dir / "mining_summary.json"
        traces_jsonl = out_dir / "mining_traces.jsonl"

        server = _start_gemma4_vllm_server(model)
        try:
            _wait_vllm_ready(server, timeout_s=600)
            rc = subprocess.run(
                [
                    "python3",
                    "-m",
                    "projects.clinician_agent.eval.eval_openclinician",
                    "--backend",
                    "openai",
                    "--base-url",
                    "http://127.0.0.1:8000/v1",
                    "--model",
                    model,
                    "--dataset-jsonl",
                    str(dataset_path),
                    "--seeds",
                    seeds,
                    "--temperature",
                    str(temperature),
                    "--max-tokens",
                    str(max_tokens),
                    "--thinking-token-budget",
                    str(thinking_token_budget),
                    "--concurrency",
                    str(concurrency),
                    "--output-json",
                    str(out_json),
                    "--traces-jsonl",
                    str(traces_jsonl),
                ],
                env=_subprocess_env_with_workspace(),
                check=False,
            ).returncode
            volume.commit()
            if rc != 0:
                raise RuntimeError(f"Hard-mining rollout run failed with exit code {rc}")
            return out_json.read_text(encoding="utf-8") if out_json.exists() else ""
        finally:
            _stop_vllm_server(server)

    @app.function(
        image=halo_image,
        gpu="H200",
        volumes={"/mnt/halo": volume},
        secrets=[modal.Secret.from_name("huggingface-secret")],
        timeout=2 * 3600,
    )
    def run_hf_eval_verify(
        model: str = "google/gemma-4-26B-A4B-it",
        adapter: str = "",
        suite: str = "openclinician",
        seeds: str = "42",
        temperature: float = 0.0,
        max_tokens: int = 4608,
        thinking_token_budget: int = 3072,
        eval_count: int = 0,
        nota_limit: int = 0,
        gsm8k_limit: int = 0,
        strip_tokens: bool = True,
        output_subdir: str = "hf-eval-verify",
    ) -> str:
        """Verify & time self-contained ``--backend hf`` judge command inside ``halo:hopper-1.3.0`` (1x H200)."""
        import json

        os.chdir("/workspace")
        for subdir in ("hf", "hf/datasets", "tmp", "checkpoints", "artifacts"):
            (Path("/mnt/halo") / subdir).mkdir(parents=True, exist_ok=True)
        out_dir = _resolve_volume_subpath(
            Path("/mnt/halo/artifacts"),
            output_subdir,
            flag_name="--output-subdir",
        )
        out_dir.mkdir(parents=True, exist_ok=True)
        cmd = build_hf_eval_command(
            model,
            out_dir,
            suite=suite,
            seeds=seeds,
            temperature=temperature,
            max_tokens=max_tokens,
            thinking_token_budget=thinking_token_budget,
            eval_count=eval_count if eval_count > 0 else None,
            nota_limit=nota_limit if nota_limit > 0 else None,
            gsm8k_limit=gsm8k_limit if gsm8k_limit > 0 else None,
            adapter=adapter.strip() or None,
        )
        env = _subprocess_env_with_workspace()
        if strip_tokens:
            for tok_key in ("HF_TOKEN", "HUGGING_FACE_HUB_TOKEN", "OPENAI_API_KEY", "WHITECIRCLE_API_KEY"):
                env.pop(tok_key, None)

        t0 = time.monotonic()
        rc = subprocess.run(cmd, env=env, check=False).returncode
        elapsed_s = round(time.monotonic() - t0, 2)
        timing = {"command": cmd, "elapsed_seconds": elapsed_s, "returncode": rc, "strip_tokens": strip_tokens}
        (out_dir / "hf_eval_timing.json").write_text(json.dumps(timing, indent=2), encoding="utf-8")
        volume.commit()
        if rc != 0:
            raise RuntimeError(f"HF backend judge verification failed with exit code {rc} after {elapsed_s}s")
        summary_path = out_dir / f"eval_{suite}_summary.json"
        return json.dumps(
            {
                "elapsed_seconds": elapsed_s,
                "summary": json.loads(summary_path.read_text(encoding="utf-8")) if summary_path.exists() else {},
            },
            indent=2,
        )


