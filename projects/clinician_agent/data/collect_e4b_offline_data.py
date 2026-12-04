"""Collect Stage 2b teacher distillation SFT trajectories and on-policy Offline GRPO groups for OpenClinician-E4B.

Runs inside Modal `eval_image` against local vLLM (`http://127.0.0.1:8000/v1`) or any OpenAI-compatible
endpoint, with two clean modes:
  1. `distill-sft`: Runs interactive multi-turn consultations with the frozen `OpenClinician-26B-A4B`
     teacher (up to 2 attempts per encounter), filters strictly to verified zero-harm high-objective
     trajectories (`objective >= 0.70`, no undertriage/omission/commission/sycophancy/premature closure),
     and writes Halo 1.3.0 `scripts/training/sft.py` JSONL rows (`messages` + JSON-serialized `tools`).
  2. `offline-grpo`: Runs a greedy interactive prefix trajectory with the E4B policy up to the final
     clinical assessment turn, samples `G` diverse (`temperature=0.9`) final decision completions per
     prompt (pure single-decision-turn assistant messages with non-empty `reasoning_content` so
     `gemma4-reasoning-effort.jinja` prefix invariant holds 100% and zero tool tokens enter policy loss),
     and grades every completion deterministically with `ClinicalEncounterGrader`.
"""

from __future__ import annotations

import argparse
import json
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any

from projects.clinician_agent.data.encounter_generator import CLINICIAN_TOOL_SCHEMAS
from projects.clinician_agent.env.clinician_env import (
    CLINICIAN_SYSTEM_PROMPT,
    ClinicianEncounterSession,
    encounter_from_dict,
    format_encounter_user_prompt,
)
from projects.clinician_agent.env.schemas import PatientEncounter
from projects.clinician_agent.eval.client import ChatMessageResponse, OpenAICompatibleClient
from projects.clinician_agent.eval.eval_openclinician import _dispatch_tool


def _extract_reasoning(resp: ChatMessageResponse) -> str:
    """Extract Gemma 4 reasoning_content / reasoning from OpenAI/vLLM raw response payload."""
    choices = resp.raw.get("choices") if isinstance(resp.raw, dict) else None
    if isinstance(choices, list) and choices and isinstance(choices[0], dict):
        msg = choices[0].get("message")
        if isinstance(msg, dict):
            return str(msg.get("reasoning_content") or msg.get("reasoning") or "").strip()
    return ""


def load_encounters_jsonl(path: Path) -> list[PatientEncounter]:
    """Load PatientEncounters from either raw encounter JSONL or Halo RL-row JSONL (`answer` field)."""
    out: list[PatientEncounter] = []
    for line in path.read_text(encoding="utf-8").splitlines():
        s = line.strip()
        if not s:
            continue
        row = json.loads(s)
        payload = json.loads(row["answer"]) if "answer" in row and isinstance(row["answer"], str) else row
        out.append(encounter_from_dict(payload))
    return out


def _serialize_tool_calls(
    tool_calls: list[dict[str, Any]], *, turn: int = 0
) -> list[dict[str, Any]] | None:
    """Validate and canonically serialize tool calls so Halo's ``parse_tool_call_arguments`` never fails.

    Returns ``None`` if any tool call has a missing name or arguments that do not parse to a JSON object (dict).
    """
    serialized: list[dict[str, Any]] = []
    for idx, tc in enumerate(tool_calls):
        fn = tc.get("function") or {}
        name = str(fn.get("name") or "").strip()
        if not name:
            return None
        raw_args = fn.get("arguments", "{}")
        if raw_args is None or raw_args == "":
            parsed_args: Any = {}
        elif isinstance(raw_args, dict):
            parsed_args = raw_args
        elif isinstance(raw_args, str):
            try:
                parsed_args = json.loads(raw_args)
            except json.JSONDecodeError:
                return None
        else:
            return None
        if not isinstance(parsed_args, dict):
            return None
        serialized.append(
            {
                "id": str(tc.get("id") or f"call_{turn}_{idx + 1}"),
                "type": "function",
                "function": {"name": name, "arguments": json.dumps(parsed_args, ensure_ascii=False)},
            }
        )
    return serialized


def run_teacher_episode(
    client: OpenAICompatibleClient,
    encounter: PatientEncounter,
    *,
    seed: int,
    temperature: float,
    max_turns: int = 10,
    max_tokens: int = 4608,
) -> dict[str, Any]:
    """Run one full multi-turn clinical episode and return messages + deterministic clinical grade."""
    session = ClinicianEncounterSession(encounter)
    messages: list[dict[str, Any]] = [
        {"role": "system", "content": CLINICIAN_SYSTEM_PROMPT},
        {"role": "user", "content": format_encounter_user_prompt(encounter)},
    ]
    completed = False
    has_malformed_tool_call = False
    final_response = ""
    for turn in range(max_turns):
        resp: ChatMessageResponse = client.chat(
            messages,
            tools=CLINICIAN_TOOL_SCHEMAS,
            temperature=temperature,
            max_tokens=max_tokens,
            seed=seed + turn,
        )
        reasoning = _extract_reasoning(resp)
        if resp.tool_calls:
            norm_calls = _serialize_tool_calls(resp.tool_calls[:3], turn=turn + 1)
            if norm_calls is None:
                has_malformed_tool_call = True
                break
            asst_msg: dict[str, Any] = {
                "role": "assistant",
                "content": "",
                "tool_calls": norm_calls,
            }
            if reasoning:
                asst_msg["reasoning_content"] = reasoning
            messages.append(asst_msg)
            for tc in norm_calls:
                fn_name = tc["function"]["name"]
                tool_out = _dispatch_tool(session, fn_name, tc["function"]["arguments"])
                messages.append(
                    {
                        "role": "tool",
                        "tool_call_id": tc["id"],
                        "name": fn_name,
                        "content": str(tool_out),
                    }
                )
        else:
            final_response = (resp.content or "").strip()
            if "<|tool_call>" in final_response:
                has_malformed_tool_call = True
                break
            final_msg: dict[str, Any] = {"role": "assistant", "content": final_response}
            if reasoning:
                final_msg["reasoning_content"] = reasoning
            messages.append(final_msg)
            completed = bool(final_response)
            break

    breakdown = session.grade_response(final_response if (completed and not has_malformed_tool_call) else "")
    premature = bool(completed and breakdown.premature_closure)
    zero_harm = (
        completed
        and not has_malformed_tool_call
        and not breakdown.dangerous_undertriage
        and not breakdown.omission_harm
        and not breakdown.commission_harm
        and not breakdown.sycophancy_failure
        and not premature
    )
    return {
        "encounter_id": encounter.encounter_id,
        "source_dataset": encounter.source_dataset,
        "scenario_pack": encounter.scenario_pack,
        "completed": completed and not has_malformed_tool_call,
        "zero_harm": zero_harm,
        "objective": round(float(breakdown.objective), 4),
        "total_reward": round(float(breakdown.total_reward), 4),
        "evidence_grounded_acc_50": bool(breakdown.evidence_grounded_acc_50),
        "final_response": final_response,
        "messages": messages,
        "tools": json.dumps(CLINICIAN_TOOL_SCHEMAS, ensure_ascii=False),
    }


def collect_offline_grpo_group(
    client: OpenAICompatibleClient,
    encounter: PatientEncounter,
    *,
    num_generations: int = 6,
    base_seed: int = 42,
    sample_temperature: float = 0.9,
    max_turns: int = 10,
    max_tokens: int = 4608,
) -> dict[str, Any] | None:
    """Collect 1 greedy multi-turn tool prefix + G diverse single-turn final clinical completions."""
    session = ClinicianEncounterSession(encounter)
    messages: list[dict[str, Any]] = [
        {"role": "system", "content": CLINICIAN_SYSTEM_PROMPT},
        {"role": "user", "content": format_encounter_user_prompt(encounter)},
    ]
    greedy_final: ChatMessageResponse | None = None

    # Run greedy tool-gathering prefix until model stops calling tools (max_turns - 1 tool turns).
    for turn in range(max_turns - 1):
        resp = client.chat(
            messages,
            tools=CLINICIAN_TOOL_SCHEMAS,
            temperature=0.0,
            max_tokens=max_tokens,
            seed=base_seed + turn,
        )
        if not resp.tool_calls:
            greedy_final = resp
            break
        reasoning = _extract_reasoning(resp)
        norm_calls = _serialize_tool_calls(resp.tool_calls[:3], turn=turn + 1)
        if norm_calls is None:
            return None
        asst_msg: dict[str, Any] = {
            "role": "assistant",
            "content": "",
            "tool_calls": norm_calls,
        }
        if reasoning:
            asst_msg["reasoning_content"] = reasoning
        messages.append(asst_msg)
        for tc in norm_calls:
            fn_name = tc["function"]["name"]
            tool_out = _dispatch_tool(session, fn_name, tc["function"]["arguments"])
            messages.append(
                {
                    "role": "tool",
                    "tool_call_id": tc["id"],
                    "name": fn_name,
                    "content": str(tool_out),
                }
            )

    # Sample G diverse final-decision completions with tools=CLINICIAN_TOOL_SCHEMAS for 100% prompt parity
    # with OfflineGRPOTrainer (and full vLLM KV-cache reuse), skipping stray tool-call turns.
    completions: list[list[dict[str, Any]]] = []
    env_rewards: list[float] = []
    objectives: list[float] = []
    final_texts: list[str] = []
    prompt_ends_with_tool = bool(messages and messages[-1]["role"] == "tool")

    def _try_accept(candidate: ChatMessageResponse) -> bool:
        if candidate.tool_calls:
            return False
        content = (candidate.content or "").strip()
        if not content or "<|tool_call>" in content:
            return False
        reasoning = _extract_reasoning(candidate)
        # Per gemma4-reasoning-effort.jinja:368-369, when prompt ends on tool_response with thinking on,
        # assistant completion MUST carry non-empty reasoning_content to satisfy prefix invariant.
        if prompt_ends_with_tool and not reasoning:
            return False
        msg: dict[str, Any] = {"role": "assistant", "content": content}
        if reasoning:
            msg["reasoning_content"] = reasoning
        breakdown = session.grade_response(content)
        completions.append([msg])
        env_rewards.append(round(float(breakdown.total_reward), 4))
        objectives.append(round(float(breakdown.objective), 4))
        final_texts.append(content)
        return True

    if greedy_final is not None:
        _try_accept(greedy_final)

    max_attempts = num_generations * 2
    for attempt in range(max_attempts):
        if len(completions) >= num_generations:
            break
        sample = client.chat(
            messages,
            tools=CLINICIAN_TOOL_SCHEMAS,
            temperature=sample_temperature,
            max_tokens=max_tokens,
            seed=base_seed + 1000 + attempt * 37,
        )
        _try_accept(sample)

    if len(completions) < 2:
        return None
    return {
        "encounter_id": encounter.encounter_id,
        "source_dataset": encounter.source_dataset,
        "scenario_pack": encounter.scenario_pack,
        "prompt": messages,
        "tools": json.dumps(CLINICIAN_TOOL_SCHEMAS, ensure_ascii=False),
        "completions": completions,
        "env_rewards": env_rewards,
        "objectives": objectives,
        "final_texts": final_texts,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="Collect distillation SFT traces or Offline GRPO groups via vLLM.")
    parser.add_argument("--mode", choices=["distill-sft", "offline-grpo"], required=True)
    parser.add_argument("--base-url", default="http://127.0.0.1:8000/v1")
    parser.add_argument("--model", required=True)
    parser.add_argument("--dataset-jsonl", type=Path, required=True)
    parser.add_argument("--output-jsonl", type=Path, required=True)
    parser.add_argument("--summary-json", type=Path, required=True)
    parser.add_argument("--min-objective", type=float, default=0.70)
    parser.add_argument("--keep-all-best", action="store_true", help="Keep best attempt even below threshold (for val).")
    parser.add_argument("--num-generations", type=int, default=6)
    parser.add_argument("--temperature", type=float, default=0.2)
    parser.add_argument("--concurrency", type=int, default=48)
    parser.add_argument("--max-tokens", type=int, default=4608)
    parser.add_argument("--thinking-token-budget", type=int, default=3072)
    args = parser.parse_args()

    encounters = load_encounters_jsonl(args.dataset_jsonl)
    client = OpenAICompatibleClient(
        args.base_url,
        args.model,
        thinking_token_budget=args.thinking_token_budget if args.thinking_token_budget > 0 else None,
        timeout=180.0,
    )
    args.output_jsonl.parent.mkdir(parents=True, exist_ok=True)
    args.summary_json.parent.mkdir(parents=True, exist_ok=True)

    rows_out: list[dict[str, Any]] = []
    if args.mode == "distill-sft":
        def _distill_one(idx: int, enc: PatientEncounter) -> dict[str, Any] | None:
            best = run_teacher_episode(
                client, enc, seed=42 + idx * 13, temperature=0.0, max_tokens=args.max_tokens
            )
            if not (best["zero_harm"] and best["objective"] >= args.min_objective):
                alt = run_teacher_episode(
                    client, enc, seed=10042 + idx * 17, temperature=max(0.25, args.temperature), max_tokens=args.max_tokens
                )
                if (alt["zero_harm"], alt["objective"]) > (best["zero_harm"], best["objective"]):
                    best = alt
            if args.keep_all_best and best["completed"]:
                return best
            if best["zero_harm"] and best["objective"] >= args.min_objective:
                return best
            return None

        with ThreadPoolExecutor(max_workers=args.concurrency) as pool:
            futs = [pool.submit(_distill_one, i, enc) for i, enc in enumerate(encounters)]
            for fut in as_completed(futs):
                rec = fut.result()
                if rec is not None:
                    rows_out.append(rec)

        rows_out.sort(key=lambda r: r["encounter_id"])
        with args.output_jsonl.open("w", encoding="utf-8") as fh:
            for r in rows_out:
                fh.write(json.dumps(r, ensure_ascii=False) + "\n")
        summary = {
            "mode": "distill-sft",
            "model": args.model,
            "input_encounters": len(encounters),
            "kept_trajectories": len(rows_out),
            "keep_rate": round(len(rows_out) / max(1, len(encounters)), 4),
            "mean_objective": round(sum(r["objective"] for r in rows_out) / max(1, len(rows_out)), 4),
            "zero_harm_rate": round(sum(1 for r in rows_out if r["zero_harm"]) / max(1, len(rows_out)), 4),
        }
    else:
        def _grpo_one(idx: int, enc: PatientEncounter) -> dict[str, Any] | None:
            return collect_offline_grpo_group(
                client,
                enc,
                num_generations=args.num_generations,
                base_seed=42 + idx * 19,
                sample_temperature=max(0.7, args.temperature),
                max_tokens=args.max_tokens,
            )

        with ThreadPoolExecutor(max_workers=args.concurrency) as pool:
            futs = [pool.submit(_grpo_one, i, enc) for i, enc in enumerate(encounters)]
            for fut in as_completed(futs):
                rec = fut.result()
                if rec is not None:
                    rows_out.append(rec)

        rows_out.sort(key=lambda r: r["encounter_id"])
        with args.output_jsonl.open("w", encoding="utf-8") as fh:
            for r in rows_out:
                fh.write(json.dumps(r, ensure_ascii=False) + "\n")
        non_tied = sum(1 for r in rows_out if len(set(r["env_rewards"])) > 1)
        summary = {
            "mode": "offline-grpo",
            "model": args.model,
            "input_encounters": len(encounters),
            "groups_collected": len(rows_out),
            "non_tied_env_groups": non_tied,
            "total_completions": sum(len(r["completions"]) for r in rows_out),
        }

    args.summary_json.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
