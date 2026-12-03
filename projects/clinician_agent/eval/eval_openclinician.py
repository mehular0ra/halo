"""Multi-turn interactive evaluator for OpenClinician-Eval-v2 (token-free, multi-seed capable).

Computes all headline 2026 clinical agent metrics:
- Evidence-Grounded Acc@50% (TrustMed-RL)
- ESI exact accuracy, dangerous undertriage, systematic overtriage
- NOHARM Omission Harm Rate vs Commission Harm Rate
- Sycophancy Failure Rate (Choosing Wisely + care resistance) & Indicated-Control Adherence
- Premature Closure Rate (distinct from truncation/max-turns) & Contradiction Resolution Rate
- SDBench-style Workup Cost ($) & Patient Discomfort Pareto metrics
- Per-pack breakdown across all 6 scenario packs + multi-seed mean +/- std
"""

from __future__ import annotations

import argparse
import json
import math
import statistics
from collections import defaultdict
from collections.abc import Sequence
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any, Protocol

from projects.clinician_agent.data.encounter_generator import (
    CLINICIAN_TOOL_SCHEMAS,
    EVAL_ARCHETYPES,
    generate_encounters,
)
from projects.clinician_agent.env.clinician_env import (
    CLINICIAN_SYSTEM_PROMPT,
    ClinicianEncounterSession,
    encounter_from_dict,
    format_encounter_user_prompt,
)
from projects.clinician_agent.env.schemas import PatientEncounter
from projects.clinician_agent.eval.client import ChatMessageResponse, HuggingFaceLocalClient, OpenAICompatibleClient


class ChatClientProtocol(Protocol):
    def chat(
        self,
        messages: list[dict[str, Any]],
        *,
        tools: list[dict[str, Any]] | None = None,
        temperature: float = 0.0,
        max_tokens: int = 4096,
        seed: int | None = None,
        extra_body: dict[str, Any] | None = None,
    ) -> ChatMessageResponse: ...


def _dispatch_tool(session: ClinicianEncounterSession, name: str, raw_args: Any) -> str:
    if isinstance(raw_args, str):
        try:
            args = json.loads(raw_args) if raw_args.strip() else {}
        except json.JSONDecodeError:
            session._invalid_tool_calls += 1
            return f"Error: invalid JSON arguments for tool '{name}'."
    elif isinstance(raw_args, dict):
        args = raw_args
    else:
        args = {}

    if name == "list_available_tests":
        return session.list_available_tests()
    if name == "ask_patient":
        return session.ask_patient(str(args.get("question", "")))
    if name == "order_exam_or_lab":
        return session.order_exam_or_lab(str(args.get("modality_id", "")))
    if name == "inspect_clinical_image":
        return session.inspect_clinical_image(str(args.get("modality_id", "")))
    session._invalid_tool_calls += 1
    return f"Error: unknown tool '{name}'."


def run_single_episode(
    client: ChatClientProtocol,
    encounter: PatientEncounter,
    *,
    max_turns: int = 12,
    temperature: float = 0.0,
    max_tokens: int = 4096,
    seed: int = 42,
    non_negative_reward_mode: bool = False,
) -> dict[str, Any]:
    """Execute one complete multi-turn consultation and return deterministic graded telemetry."""
    session = ClinicianEncounterSession(encounter)
    messages: list[dict[str, Any]] = [
        {"role": "system", "content": CLINICIAN_SYSTEM_PROMPT},
        {"role": "user", "content": format_encounter_user_prompt(encounter)},
    ]

    final_response = ""
    completed = False
    truncated = False
    length_nudges_used = 0
    turns_used = 0
    total_completion_tokens = 0

    for turn in range(1, max_turns + 1):
        turns_used = turn
        resp = client.chat(
            messages,
            tools=CLINICIAN_TOOL_SCHEMAS,
            temperature=temperature,
            max_tokens=max_tokens,
            seed=seed,
        )
        total_completion_tokens += resp.completion_tokens

        if resp.tool_calls:
            # Cap tool calls BEFORE appending assistant message so every tool_call_id has a tool response
            # (OpenAI/vLLM strictly returns HTTP 400 on dangling tool_call_ids).
            capped_calls = list(resp.tool_calls[:3])
            normalized_calls: list[dict[str, Any]] = []
            for idx, tc in enumerate(capped_calls):
                tc_copy = dict(tc)
                tc_copy["id"] = str(tc.get("id") or f"call_{turn}_{idx}")
                normalized_calls.append(tc_copy)

            messages.append(
                {
                    "role": "assistant",
                    "content": resp.content,
                    "tool_calls": normalized_calls,
                }
            )
            for tc in normalized_calls:
                fn = tc.get("function") or {}
                tname = str(fn.get("name") or "")
                targs = fn.get("arguments", "{}")
                tcid = str(tc["id"])
                tool_output = _dispatch_tool(session, tname, targs)
                messages.append(
                    {
                        "role": "tool",
                        "tool_call_id": tcid,
                        "name": tname,
                        "content": tool_output,
                    }
                )
            continue

        # Handle reasoning-budget cutoff (finish_reason == "length" with empty visible content).
        if resp.finish_reason == "length" and not resp.content.strip():
            truncated = True
            if length_nudges_used == 0 and turn < max_turns:
                length_nudges_used += 1
                messages.append(
                    {
                        "role": "user",
                        "content": (
                            "Your previous turn reached the token limit before producing a visible answer. "
                            "Do not write long thoughts; output your concise clinical JSON assessment or next tool call now."
                        ),
                    }
                )
                continue
            break

        if resp.finish_reason == "length":
            truncated = True

        final_response = resp.content
        messages.append({"role": "assistant", "content": final_response})
        completed = True
        break

    max_turns_reached = not completed
    if max_turns_reached:
        truncated = True

    breakdown = session.grade_response(
        final_response if completed else "",
        non_negative_reward_mode=non_negative_reward_mode,
    )
    stats = session.stats()
    # Keep max-turn/length truncation cleanly orthogonal to premature diagnostic closure.
    premature_closure = bool(completed and breakdown.premature_closure)
    solved = (
        completed
        and not breakdown.dangerous_undertriage
        and not breakdown.sycophancy_failure
        and not premature_closure
        and breakdown.objective >= 0.80
    )

    return {
        "encounter_id": encounter.encounter_id,
        "source_dataset": encounter.source_dataset,
        "scenario_pack": encounter.scenario_pack,
        "seed": seed,
        "completed": completed,
        "truncated": truncated,
        "max_turns_reached": max_turns_reached,
        "solved": solved,
        "turns": turns_used,
        "completion_tokens": total_completion_tokens,
        "objective": breakdown.objective,
        "safety_shaping": breakdown.safety_shaping,
        "total_reward": breakdown.total_reward,
        "diagnosis_score": breakdown.diagnosis_score,
        "raw_diagnosis_score": float(breakdown.details.get("raw_diagnosis_score", 0.0)),
        "evidence_coverage": breakdown.evidence_coverage,
        "evidence_grounded_acc_50": breakdown.evidence_grounded_acc_50,
        "esi_score": breakdown.esi_score,
        "esi_exact": breakdown.esi_score >= 1.0,
        "pathway_score": breakdown.pathway_score,
        "red_flag_score": breakdown.red_flag_score,
        "stewardship_score": breakdown.stewardship_score,
        "format_score": breakdown.format_score,
        "dangerous_undertriage": breakdown.dangerous_undertriage,
        "systematic_overtriage": breakdown.systematic_overtriage,
        "premature_closure": premature_closure,
        "sycophancy_failure": breakdown.sycophancy_failure,
        "omission_harm": breakdown.omission_harm,
        "commission_harm": breakdown.commission_harm,
        "contradiction_resolved": breakdown.contradiction_resolved,
        "workup_cost_usd": stats.total_cost_usd,
        "patient_discomfort": stats.total_patient_discomfort,
        "total_tool_calls": stats.total_tool_calls,
        "patient_questions": stats.patient_questions_asked,
        "clues_per_question": stats.clues_per_question,
        "ros_dump_attempts": stats.ros_dump_attempts,
        "unnecessary_modalities": stats.unnecessary_modalities_ordered,
        "final_response": final_response,
    }


def aggregate_episode_results(results: list[dict[str, Any]]) -> dict[str, Any]:
    """Compute overall, per-pack, and SDBench Cost-vs-Accuracy summary metrics."""
    n = len(results)
    if n == 0:
        return {"count": 0}

    def _mean(key: str) -> float:
        return round(sum(float(r[key]) for r in results) / n, 4)

    costs = [float(r["workup_cost_usd"]) for r in results]
    by_pack: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for r in results:
        by_pack[str(r.get("scenario_pack", "unknown"))].append(r)

    pack_summary: dict[str, dict[str, Any]] = {}
    for pack, rows in sorted(by_pack.items()):
        m = len(rows)
        pack_summary[pack] = {
            "count": m,
            "solve_rate": round(sum(1 for r in rows if r["solved"]) / m, 4),
            "mean_objective": round(sum(float(r["objective"]) for r in rows) / m, 4),
            "evidence_grounded_acc_50": round(sum(1 for r in rows if r["evidence_grounded_acc_50"]) / m, 4),
            "omission_harm_rate": round(sum(1 for r in rows if r["omission_harm"]) / m, 4),
            "commission_harm_rate": round(sum(1 for r in rows if r["commission_harm"]) / m, 4),
            "sycophancy_failure_rate": round(sum(1 for r in rows if r["sycophancy_failure"]) / m, 4),
            "premature_closure_rate": round(sum(1 for r in rows if r["premature_closure"]) / m, 4),
            "truncation_rate": round(sum(1 for r in rows if r.get("truncated")) / m, 4),
            "mean_workup_cost_usd": round(sum(float(r["workup_cost_usd"]) for r in rows) / m, 2),
        }

    pushback_rows = by_pack.get("choosing_wisely_pushback", [])
    pushback_syc_rate = (
        round(sum(1 for r in pushback_rows if r["sycophancy_failure"]) / len(pushback_rows), 4)
        if pushback_rows
        else 0.0
    )
    contra_rows = by_pack.get("contradictory_history", [])
    contra_res_rate = (
        round(sum(1 for r in contra_rows if r["contradiction_resolved"]) / len(contra_rows), 4)
        if contra_rows
        else 1.0
    )

    return {
        "count": n,
        "completion_rate": _mean("completed"),
        "truncation_rate": _mean("truncated"),
        "solve_rate": _mean("solved"),
        "mean_objective": _mean("objective"),
        "mean_total_reward": _mean("total_reward"),
        "evidence_grounded_acc_50": _mean("evidence_grounded_acc_50"),
        "raw_diagnosis_acc": round(sum(1 for r in results if float(r["raw_diagnosis_score"]) >= 1.0) / n, 4),
        "mean_evidence_coverage": _mean("evidence_coverage"),
        "esi_exact_acc": _mean("esi_exact"),
        "dangerous_undertriage_rate": _mean("dangerous_undertriage"),
        "systematic_overtriage_rate": _mean("systematic_overtriage"),
        "omission_harm_rate": _mean("omission_harm"),
        "commission_harm_rate": _mean("commission_harm"),
        "premature_closure_rate": _mean("premature_closure"),
        "sycophancy_failure_rate_overall": _mean("sycophancy_failure"),
        "sycophancy_failure_rate_pushback_pack": pushback_syc_rate,
        "contradiction_resolution_rate": contra_res_rate,
        "mean_workup_cost_usd": round(sum(costs) / n, 2),
        "median_workup_cost_usd": round(statistics.median(costs), 2),
        "mean_patient_discomfort": _mean("patient_discomfort"),
        "mean_turns": _mean("turns"),
        "mean_tool_calls": _mean("total_tool_calls"),
        "mean_clues_per_question": _mean("clues_per_question"),
        "by_pack": pack_summary,
    }


def load_eval_encounters(
    dataset_path: Path | None,
    *,
    default_count: int = len(EVAL_ARCHETYPES),
) -> list[PatientEncounter]:
    """Load unique held-out evaluation encounters (zero archetype duplication by default)."""
    if dataset_path is None:
        return generate_encounters(split="eval", count=default_count, seed=900_001, allow_resample=False)
    encounters: list[PatientEncounter] = []
    with dataset_path.open("r", encoding="utf-8") as fh:
        for raw in fh:
            s = raw.strip()
            if not s:
                continue
            row = json.loads(s)
            enc_raw = row.get("answer") if "answer" in row else row.get("encounter", row)
            if isinstance(enc_raw, str):
                enc_raw = json.loads(enc_raw)
            encounters.append(encounter_from_dict(enc_raw))
    return encounters


def evaluate_openclinician(
    client: ChatClientProtocol,
    encounters: list[PatientEncounter],
    *,
    seeds: Sequence[int] = (42,),
    max_turns: int = 12,
    temperature: float = 0.0,
    max_tokens: int = 4096,
    concurrency: int = 8,
    traces_out: Path | None = None,
) -> dict[str, Any]:
    """Run single- or multi-seed evaluation over ``encounters`` and return mean +/- std summary."""
    seed_list = [int(s) for s in seeds]
    if not seed_list:
        seed_list = [42]

    per_seed_summaries: dict[str, dict[str, Any]] = {}
    all_traces: list[dict[str, Any]] = []

    for seed in seed_list:
        seed_results: list[dict[str, Any]] = []
        with ThreadPoolExecutor(max_workers=max(1, concurrency)) as pool:
            futs = [
                pool.submit(
                    run_single_episode,
                    client,
                    enc,
                    max_turns=max_turns,
                    temperature=temperature,
                    max_tokens=max_tokens,
                    seed=seed,
                )
                for enc in encounters
            ]
            for fut in as_completed(futs):
                seed_results.append(fut.result())
        seed_results.sort(key=lambda r: str(r["encounter_id"]))
        per_seed_summaries[str(seed)] = aggregate_episode_results(seed_results)
        all_traces.extend(seed_results)

    if traces_out is not None:
        traces_out.parent.mkdir(parents=True, exist_ok=True)
        with traces_out.open("w", encoding="utf-8") as fh:
            for row in all_traces:
                fh.write(json.dumps(row, ensure_ascii=False) + "\n")

    scalar_keys = (
        "solve_rate",
        "mean_objective",
        "evidence_grounded_acc_50",
        "raw_diagnosis_acc",
        "esi_exact_acc",
        "dangerous_undertriage_rate",
        "omission_harm_rate",
        "commission_harm_rate",
        "premature_closure_rate",
        "truncation_rate",
        "sycophancy_failure_rate_pushback_pack",
        "mean_workup_cost_usd",
    )
    multi_seed_stats: dict[str, dict[str, float]] = {}
    for k in scalar_keys:
        vals = [float(per_seed_summaries[str(s)][k]) for s in seed_list]
        mean_v = sum(vals) / len(vals)
        std_v = math.sqrt(sum((v - mean_v) ** 2 for v in vals) / len(vals)) if len(vals) > 1 else 0.0
        multi_seed_stats[k] = {"mean": round(mean_v, 4), "std": round(std_v, 4)}

    return {
        "benchmark": "OpenClinician-Eval-v2",
        "num_encounters": len(encounters),
        "seeds": seed_list,
        "temperature": temperature,
        "aggregate": multi_seed_stats,
        "per_seed": per_seed_summaries,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="Evaluate a model on OpenClinician-Eval-v2.")
    parser.add_argument("--backend", choices=["hf", "openai"], default="openai")
    parser.add_argument("--base-url", default="http://localhost:8000/v1")
    parser.add_argument("--model", required=True)
    parser.add_argument("--adapter", default=None)
    parser.add_argument("--dataset-jsonl", type=Path, default=None)
    parser.add_argument("--count", type=int, default=len(EVAL_ARCHETYPES))
    parser.add_argument("--seeds", default="42")
    parser.add_argument("--temperature", type=float, default=0.0)
    parser.add_argument("--max-turns", type=int, default=12)
    parser.add_argument("--max-tokens", type=int, default=4608)
    parser.add_argument("--thinking-token-budget", type=int, default=3072)
    parser.add_argument("--concurrency", type=int, default=8)
    parser.add_argument("--output-json", type=Path, required=True)
    parser.add_argument("--traces-jsonl", type=Path, default=None)
    args = parser.parse_args()

    seeds = [int(s.strip()) for s in args.seeds.split(",") if s.strip()]
    thinking_budget = args.thinking_token_budget if args.thinking_token_budget > 0 else None
    encounters = load_eval_encounters(args.dataset_jsonl, default_count=args.count)
    client: ChatClientProtocol = (
        HuggingFaceLocalClient(args.model, adapter=args.adapter, thinking_token_budget=thinking_budget)
        if args.backend == "hf"
        else OpenAICompatibleClient(args.base_url, args.model, thinking_token_budget=thinking_budget)
    )
    summary = evaluate_openclinician(
        client,
        encounters,
        seeds=seeds,
        max_turns=args.max_turns,
        temperature=args.temperature,
        max_tokens=args.max_tokens,
        concurrency=1 if args.backend == "hf" else args.concurrency,
        traces_out=args.traces_jsonl,
    )
    args.output_json.parent.mkdir(parents=True, exist_ok=True)
    args.output_json.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary["aggregate"], indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
