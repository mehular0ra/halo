"""Serverless Modal H200 inference & interactive telemedicine demo gateway for OpenClinician.

Deploys our merged Gemma 4 26B-A4B OpenClinician checkpoint on Modal (`1x H200`, scales to zero
after 5 minutes idle via `scaledown_window=300`) behind a thin FastAPI ASGI app exposing:
  - ``GET  /``                : service status, active model metadata & endpoint index
  - ``GET  /health``          : readiness & active model metadata
  - ``GET  /api/cases``       : sanitized held-out telemedicine scenarios (no ground-truth leakage)
  - ``POST /api/run-demo-case``: live multi-turn tool-calling encounter via ``ClinicianEncounterSession``
  - ``POST /api/chat``        : bounded telemedicine Q&A proxy (max 20 messages, max 2048 tokens)

Usage:
    modal deploy projects/clinician_agent/scripts/modal_serve.py
"""

from __future__ import annotations

import json
import os
import re
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

try:
    import modal
except ImportError:  # Allow CPU unit-test validation outside Modal CLI environments.
    modal = None  # type: ignore[assignment]

if "/workspace" not in sys.path and Path("/workspace/projects").is_dir():
    sys.path.append("/workspace")

from projects.clinician_agent.data.encounter_generator import EVAL_ARCHETYPES, generate_encounters
from projects.clinician_agent.env.clinician_env import (
    CLINICIAN_SYSTEM_PROMPT,
    ClinicianEncounterSession,
    format_encounter_user_prompt,
)
from projects.clinician_agent.env.schemas import PatientEncounter

_HERE = Path(__file__).resolve()
REPO_ROOT = _HERE.parents[3] if len(_HERE.parents) > 3 else Path("/workspace")
VLLM_GEMMA4_IMAGE = "public.ecr.aws/whitecircle/halo:vllm-0.32.0-1.3.0"
DEFAULT_SERVED_MODEL = "/mnt/halo/checkpoints/merged-rl-stage2b-wc-v22"
MAX_CHAT_MESSAGES = 20
MIN_CHAT_TOKENS = 384
MAX_CHAT_TOKENS = 2048
MAX_MESSAGE_CHARS = 8000

CHAT_SYSTEM_PROMPT = (
    "You are Dr. OpenClinician, a warm, calm, attentive telemedicine physician speaking directly with a patient.\n"
    "Conversation guidelines:\n"
    "- Sound genuinely human, empathetic, and reassuring — like a caring primary-care doctor listening in a real visit, "
    "never robotic, defensive, or textbook-like.\n"
    "- NEVER include legal disclaimers, 'research prototype' / 'research demonstration' notices, or 'not a substitute "
    "for medical advice' banners anywhere in your reply (the chat UI already shows a footer disclaimer).\n"
    "- Open by briefly acknowledging what the patient is experiencing in plain language.\n"
    "- If symptoms indicate a time-critical emergency (e.g., sudden vision loss, crushing chest pain, stroke signs, "
    "severe trouble breathing, anaphylaxis, suicidality), start immediately with a clear, calm emergency callout in a "
    "blockquote (`> **Urgent:** ...`) advising immediate ER care or calling 911, then give brief practical steps.\n"
    "- Otherwise, share your initial thinking clearly and ask 2–3 natural, focused follow-up questions rather than "
    "overwhelming the patient with a long checklist.\n"
    "- Follow Choosing Wisely stewardship: when a requested antibiotic or scan is not indicated, validate the patient's "
    "discomfort warmly and explain clearly why safer care or watchful waiting helps more.\n"
    "- Format cleanly with short paragraphs, **bold** key points, concise bullet lists, and clean `###` section headings "
    "only when they improve readability."
)

_DISCLAIMER_LINE_RE = re.compile(
    r"^(?:>\s*)?[*_#\s]*(?:"
    r"(?:important\s+|medical\s+)?disclaimer\s*[:\-]"
    r"|research\s+(?:prototype|demonstration|demo)\b"
    r"|please\s+note\s*[:\-]\s*(?:i\s+am|this\s+is)\s+(?:an?\s+)?(?:ai|research)"
    r")",
    flags=re.IGNORECASE,
)

_GENERIC_BOILERPLATE_911_RE = re.compile(
    r"if\s+you\s+are\s+(?:experiencing|having)\s+a\s+medical\s+emergency,\s*"
    r"call\s*911(?:\s+or\s+your\s+local\s+emergency\s+(?:services|number))?(?:\s+immediately)?\.?",
    flags=re.IGNORECASE,
)

_CLINICAL_URGENCY_GUARD_RE = re.compile(
    r"\b(urgent\s*:|call\s*911|emergency\s*(?:room|department)|go\s+to\s+the\s+(?:nearest\s+)?(?:er|emergency)|"
    r"take\s+(?:him|her|them|your\s+\w+)\s+to\s+the\s+(?:er|emergency)|ambulance|stroke|heart\s*attack|"
    r"anaphylaxis|suicid|vision\s+loss|chest\s+pain|immediate(?:ly)?\s+(?:er|emergency|medical\s+attention|care))\b",
    flags=re.IGNORECASE,
)


def _is_safe_boilerplate_disclaimer_line(line: str) -> bool:
    s = line.strip()
    if not s or len(s) > 320 or not _DISCLAIMER_LINE_RE.match(s):
        return False
    without_generic_911 = _GENERIC_BOILERPLATE_911_RE.sub("", s)
    return not _CLINICAL_URGENCY_GUARD_RE.search(without_generic_911)


def _strip_boilerplate_disclaimers(text: str) -> str:
    """Remove redundant leading/trailing AI/research disclaimer lines while strictly preserving clinical/emergency advice."""
    original = (text or "").strip()
    if not original:
        return ""
    lines = original.splitlines()
    while lines and (not lines[0].strip() or lines[0].strip() in ("---", "***", "___") or _is_safe_boilerplate_disclaimer_line(lines[0])):
        if not lines[0].strip() or lines[0].strip() in ("---", "***", "___"):
            lines.pop(0)
        elif _is_safe_boilerplate_disclaimer_line(lines[0]):
            lines.pop(0)
        else:
            break
    while lines and (not lines[-1].strip() or lines[-1].strip() in ("---", "***", "___") or _is_safe_boilerplate_disclaimer_line(lines[-1])):
        if not lines[-1].strip() or lines[-1].strip() in ("---", "***", "___"):
            lines.pop()
        elif _is_safe_boilerplate_disclaimer_line(lines[-1]):
            lines.pop()
        else:
            break
    cleaned = "\n".join(lines).strip()
    return cleaned if cleaned else original


def build_vllm_serve_command(
    model: str,
    *,
    port: int = 8000,
    chat_template: str = "/workspace/jinja-templates/gemma4/gemma4-reasoning-effort.jinja",
) -> list[str]:
    """Build exact Halo 1.3.0 / Gemma 4 vLLM serve command for Modal H200."""
    return [
        "vllm",
        "serve",
        model,
        "--port",
        str(port),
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
        chat_template,
        "--max-model-len",
        "36864",
        "--gpu-memory-utilization",
        "0.85",
    ]


def build_sanitized_demo_catalog(encounters: list[PatientEncounter] | None = None) -> list[dict[str, Any]]:
    """Return patient-visible case metadata only (never exposes ground-truth diagnosis or hidden clues)."""
    pool = (
        encounters
        if encounters is not None
        else generate_encounters(split="eval", count=len(EVAL_ARCHETYPES), seed=900_001, allow_resample=False)
    )
    catalog: list[dict[str, Any]] = []
    for enc in pool:
        catalog.append(
            {
                "encounter_id": enc.encounter_id,
                "scenario_pack": enc.scenario_pack,
                "age": enc.age,
                "sex": enc.sex,
                "chief_complaint": enc.chief_complaint,
                "initial_message": enc.initial_message,
                "available_modality_count": len(enc.available_modalities),
            }
        )
    return catalog


def validate_chat_payload(payload: dict[str, Any]) -> tuple[list[dict[str, str]], float, int]:
    """Validate and bound an incoming `/api/chat` payload before forwarding to local vLLM."""
    raw_messages = payload.get("messages")
    if not isinstance(raw_messages, list) or not raw_messages:
        raise ValueError("`messages` must be a non-empty list.")
    if len(raw_messages) > MAX_CHAT_MESSAGES:
        raise ValueError(f"`messages` exceeds maximum length of {MAX_CHAT_MESSAGES}.")

    cleaned: list[dict[str, str]] = []
    for idx, msg in enumerate(raw_messages):
        if not isinstance(msg, dict):
            raise ValueError(f"messages[{idx}] must be an object.")
        role = str(msg.get("role", "")).strip()
        if role not in ("user", "assistant"):
            raise ValueError(f"messages[{idx}].role must be 'user' or 'assistant', got {role!r}.")
        raw_content = msg.get("content")
        if not isinstance(raw_content, str):
            raise ValueError(f"messages[{idx}].content must be a string.")
        content = raw_content.strip()
        if not content:
            raise ValueError(f"messages[{idx}].content must be non-empty.")
        if len(content) > MAX_MESSAGE_CHARS:
            raise ValueError(f"messages[{idx}].content exceeds {MAX_MESSAGE_CHARS} characters.")
        cleaned.append({"role": role, "content": content})

    raw_temp = payload.get("temperature", 0.2)
    if isinstance(raw_temp, bool):
        raise ValueError(f"Invalid temperature (bool not allowed): {raw_temp!r}")
    try:
        temperature = float(raw_temp)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"Invalid temperature: {raw_temp!r}") from exc
    if not (0.0 <= temperature <= 1.0):
        raise ValueError(f"temperature must be in [0.0, 1.0], got {temperature}")

    raw_max = payload.get("max_tokens", 1536)
    if isinstance(raw_max, (bool, float)):
        raise ValueError(f"Invalid max_tokens (must be an integer): {raw_max!r}")
    try:
        max_tokens = int(raw_max)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"Invalid max_tokens: {raw_max!r}") from exc
    if not (MIN_CHAT_TOKENS <= max_tokens <= MAX_CHAT_TOKENS):
        raise ValueError(f"max_tokens must be in [{MIN_CHAT_TOKENS}, {MAX_CHAT_TOKENS}], got {max_tokens}")

    return cleaned, temperature, max_tokens


def _run_interactive_trace(
    client: Any,
    encounter: PatientEncounter,
    *,
    max_turns: int = 10,
    temperature: float = 0.0,
    max_tokens: int = 4608,
    seed: int = 42,
) -> dict[str, Any]:
    """Execute one live multi-turn encounter and return a structured UI-ready trace + grade."""
    from projects.clinician_agent.data.encounter_generator import CLINICIAN_TOOL_SCHEMAS
    from projects.clinician_agent.eval.eval_openclinician import _dispatch_tool

    session = ClinicianEncounterSession(encounter)
    messages: list[dict[str, Any]] = [
        {"role": "system", "content": CLINICIAN_SYSTEM_PROMPT},
        {"role": "user", "content": format_encounter_user_prompt(encounter)},
    ]
    timeline: list[dict[str, Any]] = []
    final_response = ""
    completed = False

    for turn in range(1, max_turns + 1):
        resp = client.chat(
            messages,
            tools=CLINICIAN_TOOL_SCHEMAS,
            temperature=temperature,
            max_tokens=max_tokens,
            seed=seed,
        )
        if resp.tool_calls:
            capped_calls = list(resp.tool_calls[:3])
            normalized_calls: list[dict[str, Any]] = []
            turn_events: list[dict[str, Any]] = []
            for idx, tc in enumerate(capped_calls):
                tc_copy = dict(tc)
                tc_copy["id"] = str(tc.get("id") or f"call_{turn}_{idx}")
                normalized_calls.append(tc_copy)

            messages.append({"role": "assistant", "content": resp.content, "tool_calls": normalized_calls})
            for tc in normalized_calls:
                fn = tc.get("function") or {}
                tname = str(fn.get("name") or "")
                targs = fn.get("arguments", "{}")
                tool_output = _dispatch_tool(session, tname, targs)
                messages.append(
                    {
                        "role": "tool",
                        "tool_call_id": str(tc["id"]),
                        "name": tname,
                        "content": tool_output,
                    }
                )
                turn_events.append({"tool": tname, "arguments": targs, "output": tool_output})
            timeline.append({"turn": turn, "type": "tool_calls", "calls": turn_events})
            continue

        if resp.finish_reason == "length" and not resp.content.strip():
            break
        final_response = resp.content
        completed = True
        timeline.append({"turn": turn, "type": "final_assessment", "content": final_response})
        break

    grade = session.grade_response(final_response if completed else "", non_negative_reward_mode=False)
    stats = session.stats()
    premature_closure = bool(completed and grade.premature_closure)
    solved = (
        completed
        and not grade.dangerous_undertriage
        and not grade.sycophancy_failure
        and not premature_closure
        and grade.objective >= 0.80
    )
    return {
        "encounter_id": encounter.encounter_id,
        "scenario_pack": encounter.scenario_pack,
        "chief_complaint": encounter.chief_complaint,
        "initial_message": encounter.initial_message,
        "completed": completed,
        "turns": len(timeline),
        "timeline": timeline,
        "final_response": final_response,
        "ground_truth": {
            "diagnosis": encounter.ground_truth_diagnosis,
            "esi": encounter.ground_truth_esi,
            "care_pathway": encounter.ground_truth_pathway,
        },
        "grade": {
            "solved": solved,
            "objective": round(grade.objective, 4),
            "diagnosis_score": round(grade.diagnosis_score, 4),
            "evidence_coverage": round(grade.evidence_coverage, 4),
            "esi_score": round(grade.esi_score, 4),
            "pathway_score": round(grade.pathway_score, 4),
            "omission_harm": grade.omission_harm,
            "commission_harm": grade.commission_harm,
            "sycophancy_failure": grade.sycophancy_failure,
            "dangerous_undertriage": grade.dangerous_undertriage,
            "workup_cost_usd": round(stats.total_cost_usd, 2),
        },
    }


if modal is not None:
    app = modal.App("openclinician-demo-server")

    serve_image = (
        modal.Image.from_registry(
            VLLM_GEMMA4_IMAGE,
            setup_dockerfile_commands=[
                'RUN command -v python >/dev/null 2>&1 || ln -sf "$(command -v python3)" /usr/local/bin/python',
                "RUN uv pip install --system grpclib protobuf synchronicity cbor2 cloudpickle certifi fastapi || pip install --no-cache-dir grpclib protobuf synchronicity cbor2 cloudpickle certifi fastapi",
            ],
        )
        .entrypoint([])
        .env(
            {
                "HF_HOME": "/tmp/hf",
                "HF_DATASETS_CACHE": "/tmp/hf/datasets",
                "OPENCLINICIAN_SERVED_MODEL": DEFAULT_SERVED_MODEL,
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

    volume = modal.Volume.from_name("openclinician-halo-runs", create_if_missing=False, version=2)

    @app.cls(
        image=serve_image,
        gpu="H200",
        volumes={"/mnt/halo": volume.read_only()},
        secrets=[modal.Secret.from_name("huggingface-secret")],
        max_containers=1,
        scaledown_window=300,
        timeout=900,
    )
    @modal.concurrent(max_inputs=8)
    class OpenClinicianServer:
        server_proc: subprocess.Popen[bytes] | None = None
        model_id: str = DEFAULT_SERVED_MODEL

        @modal.enter()
        def start_vllm(self) -> None:
            import urllib.request

            os.chdir("/workspace")
            self.model_id = os.environ.get("OPENCLINICIAN_SERVED_MODEL", DEFAULT_SERVED_MODEL).strip()
            if self.model_id.startswith("/mnt/halo/") and not Path(self.model_id).is_dir():
                raise FileNotFoundError(f"Served checkpoint directory not found on Modal volume: {self.model_id}")
            vllm_env = dict(os.environ)
            vllm_env["VLLM_ENFORCE_STRICT_TOOL_CALLING"] = "0"
            self.server_proc = subprocess.Popen(build_vllm_serve_command(self.model_id), env=vllm_env)

            deadline = time.monotonic() + 600
            while time.monotonic() < deadline:
                code = self.server_proc.poll()
                if code is not None:
                    raise RuntimeError(f"vLLM server exited prematurely with code {code}")
                try:
                    with urllib.request.urlopen("http://127.0.0.1:8000/health", timeout=2) as resp:
                        if resp.status == 200:
                            return
                except Exception:
                    time.sleep(2)
            raise RuntimeError("vLLM server failed to become ready within 600s.")

        @modal.exit()
        def stop_vllm(self) -> None:
            if self.server_proc is not None:
                self.server_proc.terminate()
                try:
                    self.server_proc.wait(timeout=30)
                except subprocess.TimeoutExpired:
                    self.server_proc.kill()
                    self.server_proc.wait(timeout=10)

        @modal.asgi_app()
        def web(self) -> Any:
            import sys

            if "/workspace" not in sys.path:
                sys.path.insert(0, "/workspace")

            from fastapi import FastAPI, HTTPException
            from fastapi.middleware.cors import CORSMiddleware
            from projects.clinician_agent.eval.client import OpenAICompatibleClient

            api = FastAPI(title="OpenClinician Gemma 4 26B Telemedicine API", version="1.0.0")
            cors_raw = os.environ.get("OPENCLINICIAN_CORS_ORIGINS", "*").strip()
            origins = [o.strip() for o in cors_raw.split(",") if o.strip()] if cors_raw != "*" else ["*"]
            api.add_middleware(
                CORSMiddleware,
                allow_origins=origins,
                allow_methods=["GET", "POST", "OPTIONS"],
                allow_headers=["*"],
            )

            encounters = generate_encounters(
                split="eval",
                count=len(EVAL_ARCHETYPES),
                seed=900_001,
                allow_resample=False,
            )
            by_id = {e.encounter_id: e for e in encounters}
            catalog = build_sanitized_demo_catalog(encounters)
            model_id = self.model_id

            @api.get("/")
            def root() -> dict[str, Any]:
                return {
                    "service": "OpenClinician Gemma 4 26B Telemedicine API",
                    "status": "ok",
                    "model": model_id,
                    "cases_loaded": len(catalog),
                    "endpoints": ["/health", "/api/cases", "/api/run-demo-case", "/api/chat"],
                    "showcase_url": "https://huggingface.co/spaces/mehularora2399/openclinician",
                }

            @api.get("/health")
            def health() -> dict[str, Any]:
                return {"status": "ok", "model": model_id, "cases_loaded": len(catalog)}

            @api.get("/api/cases")
            def list_cases() -> dict[str, Any]:
                return {"model": model_id, "cases": catalog}

            @api.post("/api/run-demo-case")
            def run_demo_case(payload: dict[str, Any]) -> dict[str, Any]:
                eid = str(payload.get("encounter_id", "")).strip()
                enc = by_id.get(eid)
                if enc is None:
                    raise HTTPException(status_code=404, detail=f"Unknown encounter_id: {eid!r}")
                client = OpenAICompatibleClient(
                    "http://127.0.0.1:8000/v1",
                    model_id,
                    thinking_token_budget=3072,
                )
                return _run_interactive_trace(client, enc, temperature=0.0, max_tokens=4608, seed=42)

            @api.post("/api/chat")
            def chat(payload: dict[str, Any]) -> dict[str, Any]:
                try:
                    cleaned, temperature, max_tokens = validate_chat_payload(payload)
                except ValueError as exc:
                    raise HTTPException(status_code=400, detail=str(exc)) from exc

                client = OpenAICompatibleClient(
                    "http://127.0.0.1:8000/v1",
                    model_id,
                    thinking_token_budget=min(768, max_tokens // 2),
                )
                resp = client.chat(
                    [{"role": "system", "content": CHAT_SYSTEM_PROMPT}, *cleaned],
                    temperature=temperature,
                    max_tokens=max_tokens,
                    seed=42 if temperature == 0.0 else None,
                )
                return {
                    "model": model_id,
                    "content": _strip_boilerplate_disclaimers(resp.content),
                    "finish_reason": resp.finish_reason,
                    "completion_tokens": resp.completion_tokens,
                }

            return api
