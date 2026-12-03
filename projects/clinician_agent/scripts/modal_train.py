"""Modal deployment script for OpenClinician Stage 1 LoRA SFT, LoRA merge, and token-free evaluation.

Verified against Halo 1.3.0 ``human-docs/modal.md`` and ``docker-compose.vllm.yml``:
- Uses pinned ``public.ecr.aws/whitecircle/halo:hopper-1.3.0`` (H200) for SFT & LoRA merging.
- Uses pinned ``public.ecr.aws/whitecircle/halo:vllm-0.32.0`` for Gemma 4 vLLM evaluation (preserving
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
import time
from pathlib import Path

try:
    import modal
except ImportError:  # Allow CPU syntax/import validation outside Modal CLI environments.
    modal = None  # type: ignore[assignment]

REPO_ROOT = Path(__file__).resolve().parents[3]
HALO_HOPPER_IMAGE = "public.ecr.aws/whitecircle/halo:hopper-1.3.0"
VLLM_GEMMA4_IMAGE = "public.ecr.aws/whitecircle/halo:vllm-0.32.0"
PLACEHOLDER_DATASET_ID = "your-hf-org/openclinician-sft-v1"


def validate_dataset_id(dataset_id: str) -> str:
    cleaned = dataset_id.strip()
    if not cleaned or cleaned == PLACEHOLDER_DATASET_ID or cleaned.startswith("your-hf-org/"):
        raise ValueError(
            "Pass a real HuggingFace dataset repo ID via --dataset-id (cannot launch with placeholder "
            f"{PLACEHOLDER_DATASET_ID!r})."
        )
    return cleaned


def _subprocess_env_with_workspace() -> dict[str, str]:
    env = dict(os.environ)
    existing = env.get("PYTHONPATH", "")
    env["PYTHONPATH"] = f"/workspace:{existing}" if existing else "/workspace"
    return env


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
        modal.Image.from_registry(VLLM_GEMMA4_IMAGE)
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
        out_dir = f"/mnt/halo/checkpoints/{output_subdir}"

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
        adapter_subdir: str,
        output_subdir: str,
        streaming: bool = False,
        hub_model_id: str = "",
        private_hub: bool = True,
    ) -> str:
        """Merge a PEFT LoRA adapter using Halo 1.3.0's official ``merge_peft_adapters.py``.

        Delegates to Halo's merger so multimodal ``Gemma4ForConditionalGeneration`` keeps its full
        processor, ``generation_config.json``, persistent buffers, and adapter-key verification.
        """
        os.chdir("/workspace")
        adapter_path = Path("/mnt/halo/checkpoints") / adapter_subdir
        if not adapter_path.exists():
            raise FileNotFoundError(f"LoRA adapter directory not found on volume: {adapter_path}")
        out_path = Path("/mnt/halo/checkpoints") / output_subdir
        out_path.mkdir(parents=True, exist_ok=True)

        cmd = [
            "python3",
            "scripts/after_training/merge_peft_adapters.py",
            "--adapter_dir",
            str(adapter_path),
            "--output_dir",
            str(out_path),
            "--dtype",
            "bfloat16",
        ]
        if streaming:
            cmd.append("--streaming")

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
        output_subdir: str = "eval-base",
    ) -> int:
        import urllib.request

        os.chdir("/workspace")
        out_dir = Path(f"/mnt/halo/artifacts/{output_subdir}")
        out_dir.mkdir(parents=True, exist_ok=True)

        server = subprocess.Popen(
            [
                "vllm",
                "serve",
                model,
                "--port",
                "8000",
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
                "32768",
            ]
        )
        try:
            ready = False
            for _ in range(300):  # 600s timeout for cold 26B download + Triton compile
                exit_code = server.poll()
                if exit_code is not None:
                    raise RuntimeError(f"vLLM server exited prematurely with code {exit_code}")
                try:
                    with urllib.request.urlopen("http://127.0.0.1:8000/health", timeout=2) as resp:
                        if resp.status == 200:
                            ready = True
                            break
                except Exception:
                    time.sleep(2)
            if not ready:
                raise RuntimeError("vLLM server failed to become ready within 600s.")

            rc = subprocess.run(
                [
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
                    "--output-dir",
                    str(out_dir),
                ],
                env=_subprocess_env_with_workspace(),
                check=False,
            ).returncode
            volume.commit()
            if rc != 0:
                raise RuntimeError(f"Evaluation failed with exit code {rc}")
            return rc
        finally:
            server.terminate()
            try:
                server.wait(timeout=30)
            except subprocess.TimeoutExpired:
                server.kill()
                server.wait(timeout=10)
