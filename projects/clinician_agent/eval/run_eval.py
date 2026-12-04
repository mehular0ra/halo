"""Unified competition evaluation entrypoint for OpenClinician (``finetune.eval_command``).

Backends:
- ``--backend hf`` (default): Self-contained local ``transformers`` + optional ``peft`` runner using
  ``attn_implementation="sdpa"`` and Halo's Gemma 4 template — runs directly inside Halo's public
  training image with ZERO pre-started vLLM server and writes strictly outside the repo tree
  (default ``/tmp/openclinician_eval``).
- ``--backend openai``: Concurrent OpenAI-compatible client for fast vLLM / Baseten / Nebius runs.

Suites:
- ``openclinician`` (100% token-free):
    1. OpenClinician-Eval-v2 (or custom ``--eval-jsonl`` held-out encounter suite)
- ``core`` (default, 100% token-free):
    1. OpenClinician-Eval-v2 (unique held-out multi-turn cases across all 6 scenario packs)
    2. Stanford MedQA-NOTA (stratified INTACT + TRUE-NOTA premature-closure benchmark, MIT)
    3. General-Capability Regression Guard (GSM8K MIT + 12 non-medical instruction-following checks)
- ``companion`` (100% token-free deterministic external 2026 benchmarks):
    4. DiagnosisArena (ACL 2026, 915 cases, MIT)
    5. MedXpertQA-Text (MIT)
    6. CARE-Bench (AACL Nov 2026, Public Test 1 sequential triage timing)
    7. Full General-Capability Regression Guard (100 GSM8K + 12 non-medical IF checks)
- ``medcalc`` (100% token-free):
    8. MedCalc-Bench Verified (nsk7153/MedCalc-Bench-Verified, 1,100 cases, CC-BY-SA-4.0)
- ``all-token-free``: runs both ``core`` and ``companion``.
"""

from __future__ import annotations

import argparse
import datetime as dt
import json
import subprocess
import sys
from pathlib import Path
from typing import Any

from projects.clinician_agent.data.encounter_generator import EVAL_ARCHETYPES
from projects.clinician_agent.eval.client import HuggingFaceLocalClient, OpenAICompatibleClient
from projects.clinician_agent.eval.eval_care_bench import evaluate_care_bench, load_care_bench_prefixes
from projects.clinician_agent.eval.eval_external_mcq import (
    evaluate_mcq_benchmark,
    load_diagnosis_arena,
    load_medxpertqa_text,
)
from projects.clinician_agent.eval.eval_general_regression import evaluate_general_regression
from projects.clinician_agent.eval.eval_medcalc_verified import (
    evaluate_medcalc_verified,
    load_medcalc_verified_items,
)
from projects.clinician_agent.eval.eval_medqa_nota import evaluate_medqa_nota, load_medqa_nota_items
from projects.clinician_agent.eval.eval_openclinician import (
    ChatClientProtocol,
    evaluate_openclinician,
    load_eval_encounters,
)


def _git_head_sha() -> str:
    try:
        res = subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True, text=True, check=True)
        return res.stdout.strip()
    except Exception:
        return "unknown"


def main() -> int:
    parser = argparse.ArgumentParser(description="Unified token-free OpenClinician 2026 evaluation runner.")
    parser.add_argument("--backend", choices=["hf", "openai"], default="hf")
    parser.add_argument(
        "--suite",
        choices=["openclinician", "core", "companion", "all-token-free", "medcalc"],
        default="core",
    )
    parser.add_argument("--base-url", default="http://localhost:8000/v1")
    parser.add_argument("--model", required=True)
    parser.add_argument("--adapter", default=None, help="Optional PEFT LoRA adapter path or HF repo (hf backend).")
    parser.add_argument("--chat-template", type=Path, default=None)
    parser.add_argument("--eval-jsonl", type=Path, default=None)
    parser.add_argument("--eval-count", type=int, default=len(EVAL_ARCHETYPES))
    parser.add_argument("--seeds", default="42")
    parser.add_argument("--temperature", type=float, default=0.0)
    parser.add_argument("--max-tokens", type=int, default=4608)
    parser.add_argument(
        "--thinking-token-budget",
        type=int,
        default=3072,
        help="Per-turn reasoning cap (vLLM thinking_token_budget / HF LogitsProcessor; <=0 disables).",
    )
    parser.add_argument("--concurrency", type=int, default=12)
    parser.add_argument("--nota-limit", type=int, default=None)
    parser.add_argument("--gsm8k-limit", type=int, default=None)
    parser.add_argument("--limit-external", type=int, default=None)
    parser.add_argument("--output-dir", type=Path, default=Path("/tmp/openclinician_eval"))
    args = parser.parse_args()

    seeds = [int(s.strip()) for s in args.seeds.split(",") if s.strip()]
    if not seeds:
        seeds = [42]
    if len(seeds) > 1 and args.temperature == 0.0:
        print(
            "[run_eval] WARNING: multiple seeds requested with temperature=0.0 (greedy decoding produces "
            "identical outputs across seeds). Pass --temperature 0.2 for multi-seed variance estimation.",
            file=sys.stderr,
        )

    thinking_budget = args.thinking_token_budget if args.thinking_token_budget > 0 else None
    args.output_dir.mkdir(parents=True, exist_ok=True)
    client: ChatClientProtocol
    if args.backend == "hf":
        client = HuggingFaceLocalClient(
            args.model,
            adapter=args.adapter,
            chat_template_path=args.chat_template,
            thinking_token_budget=thinking_budget,
        )
        effective_concurrency = 1
    else:
        client = OpenAICompatibleClient(
            args.base_url,
            args.model,
            thinking_token_budget=thinking_budget,
        )
        effective_concurrency = args.concurrency

    summary: dict[str, Any] = {
        "backend": args.backend,
        "model": args.model,
        "adapter": args.adapter,
        "suite": args.suite,
        "seeds": seeds,
        "temperature": args.temperature,
        "max_tokens": args.max_tokens,
        "thinking_token_budget": thinking_budget,
        "git_sha": _git_head_sha(),
        "timestamp_utc": dt.datetime.now(dt.timezone.utc).isoformat(),
        "results": {},
    }

    out_path = args.output_dir / f"eval_{args.suite}_summary.json"

    def _flush() -> None:
        out_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")

    if args.suite in ("openclinician", "core", "all-token-free"):
        encounters = load_eval_encounters(args.eval_jsonl, default_count=args.eval_count)
        summary["results"]["openclinician_eval_v2"] = evaluate_openclinician(
            client,
            encounters,
            seeds=seeds,
            temperature=args.temperature,
            max_tokens=args.max_tokens,
            concurrency=effective_concurrency,
            traces_out=args.output_dir / "openclinician_eval_v2_traces.jsonl",
        )
        _flush()
        print("[run_eval] Completed openclinician_eval_v2", flush=True)

    if args.suite in ("core", "all-token-free"):
        nota_limit = args.nota_limit if args.nota_limit is not None else args.limit_external
        nota_items = load_medqa_nota_items(args.output_dir / "cache_medqa_nota.csv", limit=nota_limit)
        summary["results"]["medqa_nota"] = evaluate_medqa_nota(
            client,
            nota_items,
            seed=seeds[0],
            temperature=args.temperature,
            max_tokens=args.max_tokens,
            concurrency=effective_concurrency,
        )
        _flush()
        print("[run_eval] Completed medqa_nota", flush=True)

        core_gsm_limit = (
            args.gsm8k_limit
            if args.gsm8k_limit is not None
            else (args.limit_external if args.limit_external is not None else 40)
        )
        summary["results"]["general_regression"] = evaluate_general_regression(
            client,
            gsm8k_limit=core_gsm_limit,
            seed=seeds[0],
            temperature=args.temperature,
            max_tokens=args.max_tokens,
            concurrency=effective_concurrency,
        )
        _flush()
        print("[run_eval] Completed general_regression", flush=True)

    if args.suite in ("companion", "all-token-free"):
        da_items = load_diagnosis_arena(limit=args.limit_external)
        summary["results"]["diagnosis_arena"] = evaluate_mcq_benchmark(
            client,
            da_items,
            benchmark_name="DiagnosisArena (ACL 2026)",
            seed=seeds[0],
            temperature=args.temperature,
            max_tokens=args.max_tokens,
            concurrency=effective_concurrency,
        )
        _flush()
        print("[run_eval] Completed diagnosis_arena", flush=True)

        mx_items = load_medxpertqa_text(limit=args.limit_external)
        summary["results"]["medxpertqa_text"] = evaluate_mcq_benchmark(
            client,
            mx_items,
            benchmark_name="MedXpertQA-Text (MIT)",
            seed=seeds[0],
            temperature=args.temperature,
            max_tokens=args.max_tokens,
            concurrency=effective_concurrency,
        )
        _flush()
        print("[run_eval] Completed medxpertqa_text", flush=True)

        care_items = load_care_bench_prefixes(target_split="public_test_1", limit=args.limit_external)
        summary["results"]["care_bench"] = evaluate_care_bench(
            client,
            care_items,
            seed=seeds[0],
            temperature=args.temperature,
            max_tokens=args.max_tokens,
            concurrency=effective_concurrency,
        )
        _flush()
        print("[run_eval] Completed care_bench", flush=True)

        if "general_regression" not in summary["results"]:
            comp_gsm_limit = (
                args.gsm8k_limit
                if args.gsm8k_limit is not None
                else (args.limit_external if args.limit_external is not None else 100)
            )
            summary["results"]["general_regression"] = evaluate_general_regression(
                client,
                gsm8k_limit=comp_gsm_limit,
                seed=seeds[0],
                temperature=args.temperature,
                max_tokens=args.max_tokens,
                concurrency=effective_concurrency,
            )
            _flush()
            print("[run_eval] Completed general_regression", flush=True)

    if args.suite == "medcalc":
        mc_items = load_medcalc_verified_items(limit=args.limit_external)
        summary["results"]["medcalc_bench_verified"] = evaluate_medcalc_verified(
            client,
            mc_items,
            seed=seeds[0],
            temperature=args.temperature,
            max_tokens=args.max_tokens,
            concurrency=effective_concurrency,
        )
        _flush()
        print("[run_eval] Completed medcalc_bench_verified", flush=True)

    _flush()
    print(f"Wrote evaluation summary to {out_path}")
    print(json.dumps(summary["results"], indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
