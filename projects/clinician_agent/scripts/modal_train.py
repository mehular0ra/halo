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

import copy
import hashlib
import json
import os
import re
import subprocess
import tempfile
import time
from pathlib import Path
from typing import Any

try:
    import modal
except ImportError:  # Allow CPU syntax/import validation outside Modal CLI environments.
    modal = None  # type: ignore[assignment]

_HERE = Path(__file__).resolve()
REPO_ROOT = _HERE.parents[3] if len(_HERE.parents) > 3 else Path("/workspace")
HALO_HOPPER_IMAGE = "public.ecr.aws/whitecircle/halo:hopper-1.3.0"
VLLM_GEMMA4_IMAGE = "public.ecr.aws/whitecircle/halo:vllm-0.32.0-1.3.0"
PLACEHOLDER_DATASET_ID = "your-hf-org/openclinician-sft-v1"
ALLOWED_GGUF_QUANTS = ("Q4_K_M", "Q4_K_S", "Q5_K_M", "Q6_K", "Q8_0")
_GGUF_NAME_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{1,120}\.gguf$")
_BUCKET_SEGMENT_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]*$")


def validate_dataset_id(dataset_id: str) -> str:
    cleaned = dataset_id.strip()
    if not cleaned or cleaned == PLACEHOLDER_DATASET_ID or cleaned.startswith("your-hf-org/"):
        raise ValueError(
            "Pass a real HuggingFace dataset repo ID via --dataset-id (cannot launch with placeholder "
            f"{PLACEHOLDER_DATASET_ID!r})."
        )
    return cleaned


def _validate_gguf_filename(name: str) -> str:
    cleaned = name.strip()
    if not _GGUF_NAME_RE.match(cleaned) or ".." in cleaned:
        raise ValueError(
            f"Invalid GGUF output filename {name!r}; expected [A-Za-z0-9._-]+.gguf without path separators or '..'."
        )
    return cleaned


def _validate_quant_type(quant_type: str) -> str:
    cleaned = quant_type.strip().upper()
    if cleaned not in ALLOWED_GGUF_QUANTS:
        raise ValueError(f"Unsupported GGUF quant_type {quant_type!r}; expected one of {ALLOWED_GGUF_QUANTS}.")
    return cleaned


def _validate_bucket_id(bucket: str, *, flag_name: str = "--sync-bucket") -> str:
    cleaned = bucket.strip()
    parts = cleaned.split("/")
    if len(parts) != 2 or any(
        not _BUCKET_SEGMENT_RE.fullmatch(p) or p in (".", "..") or ".." in p for p in parts
    ):
        raise ValueError(f"Invalid {flag_name} {bucket!r}; expected 'owner/bucket-name' without traversal.")
    return cleaned


def _validate_bucket_uri(uri: str, *, flag_name: str) -> str:
    cleaned = uri.strip()
    if not cleaned.startswith("hf://buckets/") or any(ch.isspace() for ch in cleaned):
        raise ValueError(f"Invalid {flag_name} {uri!r}; must start with 'hf://buckets/' with no whitespace.")
    remainder = cleaned[len("hf://buckets/") :].rstrip("/")
    parts = remainder.split("/")
    if len(parts) < 2 or any(
        not _BUCKET_SEGMENT_RE.fullmatch(p) or p in (".", "..") or ".." in p for p in parts
    ):
        raise ValueError(
            f"Invalid {flag_name} {uri!r}; expected 'hf://buckets/owner/bucket[/subpath]' without traversal."
        )
    return cleaned


def normalize_gemma4_config_for_gguf(cfg: dict[str, Any]) -> dict[str, Any]:
    """Normalize Halo 1.3.0's transformers-5.24 ``per_layer_config`` back to flat Gemma 4 HF keys for llama.cpp.

    Handles both dict (numeric string keys ``"05"``/``"5"``) and list-indexed forms of ``per_layer_config``,
    partitions overrides by ``text_config.layer_types`` (``full_attention`` vs ``sliding_attention``), and
    raises ``ValueError`` instead of silently dropping ambiguous or unsupported per-layer geometry.
    Does not mutate the input dict.
    """
    out = copy.deepcopy(cfg)
    tc = out.get("text_config")
    if not isinstance(tc, dict):
        return out
    plc = tc.get("per_layer_config")
    if not plc:
        tc.pop("per_layer_config", None)
        return out

    layer_entries: dict[int, dict[str, Any]] = {}
    if isinstance(plc, dict):
        for raw_idx, entry in plc.items():
            if not isinstance(entry, dict):
                raise ValueError(f"Invalid per_layer_config entry at {raw_idx!r}: expected dict")
            try:
                layer_idx = int(str(raw_idx))
            except ValueError as exc:
                raise ValueError(f"Non-integer per_layer_config key: {raw_idx!r}") from exc
            layer_entries[layer_idx] = entry
    elif isinstance(plc, list):
        for idx, entry in enumerate(plc):
            if entry is None:
                continue
            if not isinstance(entry, dict):
                raise ValueError(f"Invalid per_layer_config entry at index {idx}: expected dict or None")
            if entry:
                layer_entries[idx] = entry
    else:
        raise ValueError(f"Unsupported per_layer_config type: {type(plc).__name__}")

    layer_types = tc.get("layer_types")
    full_entries: list[dict[str, Any]] = []
    sliding_entries: list[dict[str, Any]] = []
    if isinstance(layer_types, list) and layer_types:
        for idx, entry in sorted(layer_entries.items()):
            if idx < 0 or idx >= len(layer_types):
                raise ValueError(f"per_layer_config index {idx} out of range for layer_types (len={len(layer_types)})")
            ltype = str(layer_types[idx])
            if ltype == "full_attention":
                full_entries.append(entry)
            elif ltype == "sliding_attention":
                sliding_entries.append(entry)
            else:
                raise ValueError(f"Unsupported layer_type {ltype!r} at per_layer_config index {idx}")
    else:
        full_entries = list(layer_entries.values())

    def _single_int(entries: list[dict[str, Any]], key: str, label: str) -> int | None:
        vals = {int(e[key]) for e in entries if e.get(key) is not None}
        if len(vals) > 1:
            raise ValueError(f"Ambiguous per_layer_config {label} values for {key!r}: {sorted(vals)}")
        return next(iter(vals)) if vals else None

    sliding_hd = _single_int(sliding_entries, "head_dim", "sliding_attention")
    sliding_kv = _single_int(sliding_entries, "num_key_value_heads", "sliding_attention")
    if tc.get("head_dim") is None and sliding_hd is not None:
        tc["head_dim"] = sliding_hd
    if tc.get("num_key_value_heads") is None and sliding_kv is not None:
        tc["num_key_value_heads"] = sliding_kv

    full_hd = _single_int(full_entries, "head_dim", "full_attention")
    full_kv = _single_int(full_entries, "num_key_value_heads", "full_attention")
    if full_hd is not None:
        if tc.get("global_head_dim") is not None and int(tc["global_head_dim"]) != full_hd:
            raise ValueError(
                f"Conflicting global_head_dim ({tc['global_head_dim']}) vs per_layer_config ({full_hd})"
            )
        tc["global_head_dim"] = full_hd
    if full_kv is not None:
        base_kv = tc.get("num_key_value_heads")
        expected_global_kv = full_kv if full_kv != base_kv else None
        if tc.get("num_global_key_value_heads") is not None and int(tc["num_global_key_value_heads"]) != full_kv:
            raise ValueError(
                f"Conflicting num_global_key_value_heads ({tc['num_global_key_value_heads']}) vs per_layer_config ({full_kv})"
            )
        tc["num_global_key_value_heads"] = expected_global_kv

    # Guard against silently dropping unexpected per-layer MLP overrides (e.g. non-uniform intermediate_size).
    base_inter = tc.get("intermediate_size")
    for idx, entry in sorted(layer_entries.items()):
        extra_keys = set(entry.keys()) - {"head_dim", "num_key_value_heads", "intermediate_size"}
        if extra_keys:
            raise ValueError(f"Unsupported per_layer_config keys at layer {idx}: {sorted(extra_keys)}")
        if "intermediate_size" in entry and entry["intermediate_size"] is not None:
            isize = int(entry["intermediate_size"])
            double_ok = bool(tc.get("use_double_wide_mlp")) and base_inter is not None and isize == 2 * int(base_inter)
            if base_inter is None or (isize != int(base_inter) and not double_ok):
                raise ValueError(
                    f"Cannot flatten non-uniform per_layer_config intermediate_size={isize} at layer {idx} "
                    f"(base={base_inter}, use_double_wide_mlp={tc.get('use_double_wide_mlp')})"
                )

    tc.pop("per_layer_config", None)
    return out


def _detect_model_is_moe(model: str) -> bool:
    """Detect whether a local or HF Hub Gemma 4 checkpoint uses MoE routing from its ``config.json``."""
    model_path = Path(model)
    cfg_path = model_path / "config.json"
    if cfg_path.is_file():
        cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
    elif model.startswith(("/", ".", "~")) or model_path.exists():
        raise FileNotFoundError(f"Local model path is missing config.json: {cfg_path}")
    else:
        from huggingface_hub import hf_hub_download

        downloaded = hf_hub_download(repo_id=model, filename="config.json")
        cfg = json.loads(Path(downloaded).read_text(encoding="utf-8"))
    tc = cfg.get("text_config", cfg) if isinstance(cfg, dict) else {}
    if not isinstance(tc, dict):
        return False
    if tc.get("enable_moe_block") is False:
        return False
    return bool(tc.get("enable_moe_block")) or int(tc.get("num_experts") or 0) > 1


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

    gguf_image = (
        modal.Image.debian_slim(python_version="3.12")
        .apt_install("git", "cmake", "build-essential", "libgomp1")
        .run_commands(
            "git clone --depth 1 https://github.com/ggml-org/llama.cpp.git /opt/llama.cpp",
            "cmake -S /opt/llama.cpp -B /opt/llama.cpp/build -DGGML_NATIVE=OFF -DLLAMA_CURL=OFF -DLLAMA_OPENSSL=OFF -DCMAKE_BUILD_TYPE=Release",
            "cmake --build /opt/llama.cpp/build --target llama-quantize llama-cli -j $(nproc)",
            "pip install --no-cache-dir --index-url https://download.pytorch.org/whl/cpu torch",
            "pip install --no-cache-dir /opt/llama.cpp/gguf-py numpy safetensors sentencepiece 'transformers>=5.0.0' protobuf tiktoken 'huggingface_hub>=1.8.0'",
            "hf buckets cp --help >/dev/null",
        )
        .env({"HF_HOME": "/mnt/halo/hf"})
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
        bucket_sync_uri: str = "",
    ) -> str:
        """Merge a PEFT LoRA adapter using Halo 1.3.0's official ``merge_peft_adapters.py``.

        Supports a Modal volume checkpoint (``adapter_subdir``), a Hugging Face Hub adapter repo
        (``adapter_repo_id`` + optional ``adapter_subfolder``), or an HF Bucket checkpoint URI
        (``adapter_bucket_uri``), keeping Gemma 4's multimodal processor, ``generation_config.json``,
        persistent buffers, and adapter-key verification intact.
        """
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
        safe_sync_uri = (
            _validate_bucket_uri(bucket_sync_uri, flag_name="--bucket-sync-uri") if bucket_sync_uri.strip() else ""
        )
        safe_adapter_bucket_uri = (
            _validate_bucket_uri(adapter_bucket_uri, flag_name="--adapter-bucket-uri")
            if adapter_bucket_uri.strip()
            else ""
        )
        safe_sub = adapter_subfolder.strip().strip("/")
        if safe_sub:
            if any(ch in safe_sub for ch in ("*", "?", "[", "]")):
                raise ValueError(f"Glob metacharacters not allowed in --adapter-subfolder: {adapter_subfolder!r}")
            # Fail fast on traversal before creating volume dirs or downloading.
            _resolve_volume_subpath(Path("/tmp/oc_sub_check"), safe_sub, flag_name="--adapter-subfolder")

        os.chdir("/workspace")
        for subdir in ("hf", "hf/datasets", "tmp", "checkpoints", "artifacts"):
            (Path("/mnt/halo") / subdir).mkdir(parents=True, exist_ok=True)
        out_path = _resolve_volume_subpath(
            Path("/mnt/halo/checkpoints"),
            output_subdir,
            flag_name="--output-subdir",
        )
        out_path.mkdir(parents=True, exist_ok=True)

        with tempfile.TemporaryDirectory(prefix="oc_adapter_") as tmp_dir:
            tmp_path = Path(tmp_dir)
            if safe_adapter_bucket_uri:
                sync_rc = subprocess.run(
                    ["hf", "buckets", "sync", safe_adapter_bucket_uri, str(tmp_path)],
                    check=False,
                ).returncode
                if sync_rc != 0:
                    raise RuntimeError(f"hf buckets sync failed ({sync_rc}) for {safe_adapter_bucket_uri}")
                adapter_path = tmp_path
            elif adapter_repo_id.strip():
                from huggingface_hub import snapshot_download

                allow_patterns = [f"{safe_sub}/*"] if safe_sub else None
                snapshot_download(
                    repo_id=adapter_repo_id.strip(),
                    local_dir=str(tmp_path),
                    allow_patterns=allow_patterns,
                )
                adapter_path = (
                    _resolve_volume_subpath(tmp_path, safe_sub, flag_name="--adapter-subfolder")
                    if safe_sub
                    else tmp_path
                )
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
        if safe_sync_uri:
            sync_rc = subprocess.run(["hf", "buckets", "sync", str(out_path), safe_sync_uri], check=False).returncode
            if sync_rc != 0:
                raise RuntimeError(f"hf buckets sync failed ({sync_rc}) for {safe_sync_uri}")
        return str(out_path)

    def _start_gemma4_vllm_server(model: str) -> subprocess.Popen[bytes]:
        vllm_env = dict(os.environ)
        vllm_env["VLLM_ENFORCE_STRICT_TOOL_CALLING"] = "0"
        cmd = [
            "vllm",
            "serve",
            model,
            "--port",
            "8000",
            "--dtype",
            "auto",
        ]
        if _detect_model_is_moe(model):
            cmd.extend(["--moe-backend", "triton"])
        cmd.extend(
            [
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
            ]
        )
        return subprocess.Popen(cmd, env=vllm_env)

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

    @app.function(
        image=gguf_image,
        cpu=16.0,
        memory=65536,
        ephemeral_disk=524288,
        volumes={"/mnt/halo": volume},
        secrets=[modal.Secret.from_name("huggingface-secret")],
        timeout=2 * 3600,
    )
    def export_gguf_q4(
        checkpoint_subdir: str,
        output_name: str,
        quant_type: str = "Q4_K_M",
        sync_bucket: str = "mehularora2399/openclinician-halo-runs",
        run_smoke_test: bool = True,
    ) -> str:
        """Convert a merged BF16 Gemma 4 checkpoint on the Modal Volume to quantized GGUF + run offline llama-cli smoke test."""
        import shutil

        safe_quant = _validate_quant_type(quant_type)
        safe_name = _validate_gguf_filename(output_name)
        bucket_clean = _validate_bucket_id(sync_bucket, flag_name="--sync-bucket") if sync_bucket.strip() else ""

        ckpt_path = _resolve_volume_subpath(
            Path("/mnt/halo/checkpoints"),
            checkpoint_subdir,
            flag_name="--checkpoint-subdir",
        )
        if not ckpt_path.is_dir():
            raise FileNotFoundError(f"Merged checkpoint directory not found: {ckpt_path}")
        cfg_file = ckpt_path / "config.json"
        if not cfg_file.is_file():
            raise FileNotFoundError(f"Checkpoint missing config.json: {ckpt_path}")
        if not any(ckpt_path.glob("*.safetensors")):
            raise FileNotFoundError(f"Checkpoint missing .safetensors shards: {ckpt_path}")

        gguf_dir = Path("/mnt/halo/gguf")
        gguf_dir.mkdir(parents=True, exist_ok=True)
        out_gguf = _resolve_volume_subpath(gguf_dir, safe_name, flag_name="--output-name")
        smoke_json = gguf_dir / f"{out_gguf.stem}_smoke.json"

        t0 = time.monotonic()
        llama_commit = subprocess.check_output(
            ["git", "-C", "/opt/llama.cpp", "rev-parse", "--short", "HEAD"],
            text=True,
        ).strip()

        with tempfile.TemporaryDirectory(prefix="oc_gguf_stage_") as tmp_dir:
            tmp_path = Path(tmp_dir)
            stage_dir = tmp_path / "hf_staged"
            stage_dir.mkdir(parents=True, exist_ok=True)
            for item in ckpt_path.iterdir():
                if item.name == "config.json":
                    continue
                (stage_dir / item.name).symlink_to(item)
            raw_cfg = json.loads(cfg_file.read_text(encoding="utf-8"))
            norm_cfg = normalize_gemma4_config_for_gguf(raw_cfg)
            (stage_dir / "config.json").write_text(json.dumps(norm_cfg, indent=2), encoding="utf-8")

            bf16_gguf = tmp_path / "intermediate_bf16.gguf"
            tmp_gguf = tmp_path / safe_name
            try:
                conv_cmd = [
                    "python3",
                    "/opt/llama.cpp/convert_hf_to_gguf.py",
                    str(stage_dir),
                    "--outfile",
                    str(bf16_gguf),
                    "--outtype",
                    "bf16",
                ]
                rc_conv = subprocess.run(conv_cmd, check=False).returncode
                if rc_conv != 0 or not bf16_gguf.is_file():
                    raise RuntimeError(f"convert_hf_to_gguf.py failed (rc={rc_conv}) for {checkpoint_subdir}")

                quant_cmd = [
                    "/opt/llama.cpp/build/bin/llama-quantize",
                    str(bf16_gguf),
                    str(tmp_gguf),
                    safe_quant,
                    "16",
                ]
                rc_quant = subprocess.run(quant_cmd, check=False).returncode
                if rc_quant != 0 or not tmp_gguf.is_file():
                    raise RuntimeError(f"llama-quantize {safe_quant} failed (rc={rc_quant}) for {checkpoint_subdir}")
            finally:
                if bf16_gguf.exists():
                    bf16_gguf.unlink()

            size_bytes = tmp_gguf.stat().st_size
            hasher = hashlib.sha256()
            with tmp_gguf.open("rb") as fh:
                for chunk in iter(lambda: fh.read(8 * 1024 * 1024), b""):
                    hasher.update(chunk)
            sha256_hex = hasher.hexdigest()

            smoke_report: dict[str, Any] = {
                "checkpoint_subdir": checkpoint_subdir,
                "gguf_file": out_gguf.name,
                "quant_type": safe_quant,
                "llama_cpp_commit": llama_commit,
                "size_bytes": size_bytes,
                "size_gib": round(size_bytes / (1024**3), 3),
                "sha256": sha256_hex,
                "conversion_elapsed_seconds": round(time.monotonic() - t0, 2),
            }

            if run_smoke_test:
                cli_bin = "/opt/llama.cpp/build/bin/llama-cli"
                help_res = subprocess.run(
                    [cli_bin, "--help"],
                    capture_output=True,
                    text=True,
                    check=False,
                )
                help_text = f"{help_res.stdout}\n{help_res.stderr}"
                smoke_prompt = (
                    "A 62-year-old patient calls a rural clinic reporting sudden, painless complete vision loss "
                    "in the right eye that started 20 minutes ago. Give concise urgent triage guidance in 3 bullet points."
                )
                cli_cmd = [
                    cli_bin,
                    "-m",
                    str(tmp_gguf),
                    "-p",
                    smoke_prompt,
                    "-n",
                    "384",
                    "--temp",
                    "0.0",
                    "-s",
                    "42",
                    "-t",
                    "16",
                    "-c",
                    "2048",
                ]
                if "--no-display-prompt" in help_text:
                    cli_cmd.append("--no-display-prompt")
                if "--single-turn" in help_text:
                    cli_cmd.append("--single-turn")
                elif "-no-cnv" in help_text or "--no-conversation" in help_text:
                    cli_cmd.append("-no-cnv")

                t_smoke = time.monotonic()
                smoke_res = subprocess.run(
                    cli_cmd,
                    stdin=subprocess.DEVNULL,
                    capture_output=True,
                    text=True,
                    timeout=600,
                    check=False,
                )
                smoke_elapsed = round(time.monotonic() - t_smoke, 2)
                combined_perf = f"{smoke_res.stderr}\n{smoke_res.stdout}"
                m_prompt = re.search(
                    r"prompt eval time\s*=.*?([0-9]+(?:\.[0-9]+)?)\s*tokens per second",
                    combined_perf,
                )
                m_eval = re.search(
                    r"(?<!prompt )eval time\s*=.*?([0-9]+(?:\.[0-9]+)?)\s*tokens per second",
                    combined_perf,
                )
                if not m_eval:
                    m_eval = re.search(
                        r"Generation:\s*([0-9]+(?:\.[0-9]+)?)\s*t/s",
                        combined_perf,
                    )
                if not m_prompt:
                    m_prompt = re.search(
                        r"Prompt:\s*([0-9]+(?:\.[0-9]+)?)\s*t/s",
                        combined_perf,
                    )
                raw_out = smoke_res.stdout.strip()
                generated_only = raw_out[len(smoke_prompt) :].strip() if raw_out.startswith(smoke_prompt) else raw_out
                smoke_report["smoke_test"] = {
                    "returncode": smoke_res.returncode,
                    "elapsed_seconds": smoke_elapsed,
                    "prompt_tok_per_s": float(m_prompt.group(1)) if m_prompt else None,
                    "gen_tok_per_s": float(m_eval.group(1)) if m_eval else None,
                    "output_text": generated_only[:2000],
                    "stderr_tail": smoke_res.stderr.strip()[-1000:],
                }
                if smoke_res.returncode != 0 or len(generated_only) < 20:
                    raise RuntimeError(
                        f"Offline llama-cli smoke test failed (rc={smoke_res.returncode}, "
                        f"gen_len={len(generated_only)}): {smoke_res.stderr[-500:]}"
                    )

            if bucket_clean:
                smoke_report["bucket_gguf_uri"] = f"hf://buckets/{bucket_clean}/gguf/{out_gguf.name}"
                smoke_report["bucket_smoke_uri"] = f"hf://buckets/{bucket_clean}/gguf/{smoke_json.name}"

            # Atomically publish verified GGUF and smoke report onto the shared Modal Volume.
            vol_tmp_gguf = gguf_dir / f".{out_gguf.name}.{os.getpid()}.tmp"
            vol_tmp_json = gguf_dir / f".{smoke_json.name}.{os.getpid()}.tmp"
            try:
                shutil.copy2(tmp_gguf, vol_tmp_gguf)
                os.replace(vol_tmp_gguf, out_gguf)
                vol_tmp_json.write_text(json.dumps(smoke_report, indent=2), encoding="utf-8")
                os.replace(vol_tmp_json, smoke_json)
            finally:
                for leftover in (vol_tmp_gguf, vol_tmp_json):
                    if leftover.exists():
                        leftover.unlink()

        volume.commit()

        if bucket_clean:
            for local_file, remote_uri in (
                (out_gguf, smoke_report["bucket_gguf_uri"]),
                (smoke_json, smoke_report["bucket_smoke_uri"]),
            ):
                rc_cp = subprocess.run(
                    ["hf", "buckets", "cp", str(local_file), remote_uri],
                    check=False,
                ).returncode
                if rc_cp != 0:
                    raise RuntimeError(f"hf buckets cp failed (rc={rc_cp}) for {remote_uri}")

        return json.dumps(smoke_report, indent=2)

    @app.function(
        image=halo_image,
        gpu="H200",
        volumes={"/mnt/halo": volume},
        secrets=[modal.Secret.from_name("huggingface-secret")],
        timeout=3 * 3600,
    )
    def train_halo_lora_1gpu(
        mode: str,
        dataset_id: str,
        output_subdir: str,
        model_checkpoint_subdir: str = "",
        hub_model_id: str = "",
    ) -> int:
        """Run Halo 1.3.0 LoRA SFT or Offline GRPO on 1x H200 for dense Gemma 4 E4B (Apache-2.0)."""
        mode_map = {
            "sft": (
                "scripts/training/sft.py",
                Path("/workspace/projects/clinician_agent/configs/sft_gemma4_e4b_lora.yaml"),
            ),
            "offline_grpo": (
                "scripts/training/grpo/offline.py",
                Path("/workspace/projects/clinician_agent/configs/offline_grpo_gemma4_e4b_lora_wc.yaml"),
            ),
        }
        if mode not in mode_map:
            raise ValueError(f"Unsupported mode {mode!r}; expected one of {tuple(mode_map)}.")
        resolved_dataset = validate_dataset_id(dataset_id)
        safe_hub = _validate_bucket_id(hub_model_id, flag_name="--hub-model-id") if hub_model_id.strip() else ""
        out_dir = _resolve_volume_subpath(
            Path("/mnt/halo/checkpoints"),
            output_subdir,
            flag_name="--output-subdir",
        )
        model_override = ""
        if model_checkpoint_subdir.strip():
            ckpt_dir = _resolve_volume_subpath(
                Path("/mnt/halo/checkpoints"),
                model_checkpoint_subdir,
                flag_name="--model-checkpoint-subdir",
            )
            if not (ckpt_dir / "config.json").is_file():
                raise FileNotFoundError(f"Base checkpoint missing config.json: {ckpt_dir}")
            model_override = str(ckpt_dir)

        for subdir in ("hf", "hf/datasets", "tmp", "checkpoints", "datasets", "artifacts"):
            (Path("/mnt/halo") / subdir).mkdir(parents=True, exist_ok=True)
        os.chdir("/workspace")

        script_path, cfg_path = mode_map[mode]
        text = cfg_path.read_text(encoding="utf-8")
        updated, n_ds = re.subn(
            r"(?m)^(dataset:\s*\n-\s+)\S+",
            lambda m: f"{m.group(1)}{resolved_dataset}",
            text,
            count=1,
        )
        if n_ds != 1:
            raise RuntimeError(f"Could not patch `dataset:` entry in {cfg_path}")
        if model_override:
            updated, n_mod = re.subn(
                r"(?m)^model_name_or_path:\s*\S+",
                lambda _: f"model_name_or_path: {model_override}",
                updated,
                count=1,
            )
            if n_mod != 1:
                raise RuntimeError(f"Could not patch `model_name_or_path:` entry in {cfg_path}")

        patched = Path(f"/tmp/halo_{mode}_1gpu.yaml")
        patched.write_text(updated, encoding="utf-8")

        cmd = [
            "torchrun",
            "--nproc_per_node=1",
            script_path,
            str(patched),
            f"--output_dir={out_dir}",
            "--report_to=none",
        ]
        if safe_hub:
            from huggingface_hub import HfApi

            HfApi().create_repo(repo_id=safe_hub, repo_type="model", private=True, exist_ok=True)
            cmd.extend(["--push_to_hub=true", f"--hub_model_id={safe_hub}"])

        rc = subprocess.run(cmd, check=False).returncode
        volume.commit()
        if rc != 0:
            raise RuntimeError(f"Halo {mode} 1xH200 training failed with exit code {rc}")
        return rc

    @app.function(
        image=eval_image,
        gpu="H200",
        volumes={"/mnt/halo": volume},
        secrets=[modal.Secret.from_name("huggingface-secret")],
        timeout=2 * 3600,
    )
    def collect_e4b_rollouts(
        mode: str,
        model: str,
        dataset_volume_relpath: str,
        output_subdir: str,
        output_filename: str = "rollouts.jsonl",
        min_objective: float = 0.70,
        keep_all_best: bool = False,
        num_generations: int = 6,
        temperature: float = 0.25,
        concurrency: int = 48,
    ) -> str:
        """Run fast vLLM rollout collection on Modal H200 for E4B teacher distillation SFT or Offline GRPO."""
        if mode not in ("distill-sft", "offline-grpo"):
            raise ValueError(f"Unsupported collect mode {mode!r}; expected 'distill-sft' or 'offline-grpo'.")
        if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9._-]{1,100}\.jsonl", output_filename.strip()) or ".." in output_filename:
            raise ValueError(f"Invalid --output-filename: {output_filename!r}")
        dataset_path = _resolve_volume_subpath(
            Path("/mnt/halo"),
            dataset_volume_relpath,
            flag_name="--dataset-volume-relpath",
        )
        if not dataset_path.is_file():
            raise FileNotFoundError(f"Dataset JSONL not found on Modal volume: {dataset_path}")
        out_dir = _resolve_volume_subpath(
            Path("/mnt/halo/artifacts"),
            output_subdir,
            flag_name="--output-subdir",
        )
        out_dir.mkdir(parents=True, exist_ok=True)
        out_jsonl = _resolve_volume_subpath(out_dir, output_filename.strip(), flag_name="--output-filename")
        summary_json = out_dir / f"{out_jsonl.stem}_summary.json"

        os.chdir("/workspace")
        for subdir in ("hf", "hf/datasets", "tmp", "checkpoints", "artifacts", "datasets"):
            (Path("/mnt/halo") / subdir).mkdir(parents=True, exist_ok=True)

        server = _start_gemma4_vllm_server(model)
        try:
            _wait_vllm_ready(server, timeout_s=600)
            cmd = [
                "python3",
                "-m",
                "projects.clinician_agent.data.collect_e4b_offline_data",
                "--mode",
                mode,
                "--base-url",
                "http://127.0.0.1:8000/v1",
                "--model",
                model,
                "--dataset-jsonl",
                str(dataset_path),
                "--output-jsonl",
                str(out_jsonl),
                "--summary-json",
                str(summary_json),
                "--min-objective",
                str(min_objective),
                "--num-generations",
                str(num_generations),
                "--temperature",
                str(temperature),
                "--concurrency",
                str(concurrency),
            ]
            if keep_all_best:
                cmd.append("--keep-all-best")
            rc = subprocess.run(cmd, env=_subprocess_env_with_workspace(), check=False).returncode
            volume.commit()
            if rc != 0:
                raise RuntimeError(f"collect_e4b_offline_data ({mode}) failed with exit code {rc}")
            return summary_json.read_text(encoding="utf-8") if summary_json.exists() else ""
        finally:
            _stop_vllm_server(server)


