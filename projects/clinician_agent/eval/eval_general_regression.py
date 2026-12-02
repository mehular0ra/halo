"""Token-free general-capability regression guard for OpenClinician post-training (BLOCK-14).

Verifies that medical SFT + Environmental GRPO does NOT cause catastrophic forgetting or
clinical-template collapse on non-medical tasks:
1. ``openai/gsm8k`` (config ``main``, split ``test``, MIT, ungated): deterministic multi-step
   quantitative reasoning slice (pinned seed=2026).
2. Deterministic General Instruction-Following & Format Compliance Suite (12 zero-dependency
   non-medical checks testing strict JSON schema adherence, exact counts, forbidden-word
   avoidance, sorting, CSV formatting, and code-block formatting — catching clinical JSON collapse).
"""

from __future__ import annotations

import argparse
import json
import random
import re
from concurrent.futures import ThreadPoolExecutor, as_completed
from decimal import Decimal, InvalidOperation
from pathlib import Path
from typing import Any, Callable

from projects.clinician_agent.eval.client import HuggingFaceLocalClient, OpenAICompatibleClient
from projects.clinician_agent.eval.eval_external_mcq import _fetch_hf_rows
from projects.clinician_agent.eval.eval_openclinician import ChatClientProtocol

GSM8K_SYSTEM_PROMPT = (
    "You are a careful, concise problem solver. Solve the math word problem step by step, "
    "and end your response with `#### <final_number>` on the last line."
)

_NUM_RE = re.compile(r"-?\d[\d,]*(?:\.\d+)?")
_HASH_ANS_RE = re.compile(r"####\s*\$?\s*(-?\d[\d,]*(?:\.\d+)?)")
_FINAL_ANS_RE = re.compile(
    r"(?:final\s+answer|answer)\s*(?:is|:|=)\s*\$?\s*(-?\d[\d,]*(?:\.\d+)?)",
    flags=re.IGNORECASE,
)


def _normalize_number(raw: str) -> str | None:
    cleaned = raw.replace(",", "").replace("$", "").strip()
    if not cleaned:
        return None
    try:
        dec = Decimal(cleaned).normalize()
        # Avoid scientific notation on integers like 1E+2
        s = format(dec, "f")
        if "." in s:
            s = s.rstrip("0").rstrip(".")
        return s if s != "-0" else "0"
    except InvalidOperation:
        return None


def parse_gsm8k_gold(answer_text: str) -> str | None:
    m = _HASH_ANS_RE.search(answer_text or "")
    if m:
        return _normalize_number(m.group(1))
    nums = _NUM_RE.findall(answer_text or "")
    return _normalize_number(nums[-1]) if nums else None


def parse_gsm8k_prediction(raw_text: str) -> str | None:
    if not raw_text or not raw_text.strip():
        return None
    # 1. Explicit `#### <number>`
    hash_matches = _HASH_ANS_RE.findall(raw_text)
    if hash_matches:
        return _normalize_number(hash_matches[-1])
    # 2. JSON fallback if model outputs `{"answer": 18}`
    fenced = re.findall(r"```(?:json)?\s*(\{.*?\})\s*```", raw_text, flags=re.DOTALL | re.IGNORECASE)
    if fenced:
        try:
            obj = json.loads(fenced[-1])
            if isinstance(obj, dict) and "answer" in obj and obj["answer"] is not None:
                norm = _normalize_number(str(obj["answer"]))
                if norm is not None:
                    return norm
        except json.JSONDecodeError:
            pass
    # 3. Explicit "final answer is ..."
    final_matches = _FINAL_ANS_RE.findall(raw_text)
    if final_matches:
        return _normalize_number(final_matches[-1])
    # 4. Last numeric token in response
    nums = _NUM_RE.findall(raw_text)
    return _normalize_number(nums[-1]) if nums else None


def load_gsm8k_subset(*, sample_size: int = 100, seed: int = 2026) -> list[dict[str, Any]]:
    """Load a deterministically pinned subset of ``openai/gsm8k`` (MIT, ungated)."""
    raw = _fetch_hf_rows("openai/gsm8k", "main", "test", limit=None)
    indices = list(range(len(raw)))
    random.Random(seed).shuffle(indices)
    selected = [raw[i] for i in indices[: min(sample_size, len(raw))]]
    items: list[dict[str, Any]] = []
    for idx, row in enumerate(selected):
        gold = parse_gsm8k_gold(str(row.get("answer", "")))
        items.append(
            {
                "id": f"gsm8k_{idx}",
                "question": str(row.get("question", "")).strip(),
                "gold": gold,
            }
        )
    return items


def _extract_json_obj(text: str) -> dict[str, Any] | None:
    fenced = re.findall(r"```(?:json)?\s*(\{.*?\})\s*```", text, flags=re.DOTALL | re.IGNORECASE)
    cand = fenced[-1] if fenced else None
    if cand is None:
        s, e = text.find("{"), text.rfind("}")
        if s != -1 and e > s:
            cand = text[s : e + 1]
    if not cand:
        return None
    try:
        parsed = json.loads(cand)
        return parsed if isinstance(parsed, dict) else None
    except json.JSONDecodeError:
        return None


def _build_instruction_following_suite() -> list[dict[str, Any]]:
    """12 deterministic non-medical instruction-following & format checks (zero API keys)."""
    return [
        {
            "id": "if_exact_bullets_3",
            "prompt": "List exactly 3 capital cities in Europe as markdown bullets starting with '- '. Output nothing else.",
            "check": lambda out: len([ln for ln in out.strip().splitlines() if ln.strip().startswith("- ")]) == 3
            and len([ln for ln in out.strip().splitlines() if ln.strip()]) == 3,
        },
        {
            "id": "if_json_book_schema",
            "prompt": (
                "Return ONLY a valid JSON object with exact keys "
                '`"title"` (string), `"year"` (integer), and `"genres"` (non-empty list of strings) '
                "for the novel Dune."
            ),
            "check": lambda out: (
                (obj := _extract_json_obj(out)) is not None
                and set(obj.keys()) == {"title", "year", "genres"}
                and isinstance(obj["title"], str)
                and isinstance(obj["year"], int)
                and not isinstance(obj["year"], bool)
                and isinstance(obj["genres"], list)
                and len(obj["genres"]) >= 1
            ),
        },
        {
            "id": "if_forbidden_word_weather",
            "prompt": (
                "Write a 2-sentence explanation of how rain forms without using the letter-sequence "
                "'water' or 'cloud' anywhere in your response."
            ),
            "check": lambda out: len(out.strip()) >= 40
            and "water" not in out.lower()
            and "cloud" not in out.lower(),
        },
        {
            "id": "if_alphabetical_sort",
            "prompt": (
                "Sort these words strictly alphabetically and output them as a single comma-separated line "
                "with no extra text: mango, apricot, kiwi, banana, fig"
            ),
            "check": lambda out: [w.strip().lower() for w in out.strip().splitlines()[-1].split(",")]
            == ["apricot", "banana", "fig", "kiwi", "mango"],
        },
        {
            "id": "if_word_count_range",
            "prompt": "Write a single paragraph explaining why bridges use triangles. Use between 25 and 45 words total.",
            "check": lambda out: 25 <= len(re.findall(r"\b[\w'-]+\b", out)) <= 45,
        },
        {
            "id": "if_csv_three_rows",
            "prompt": (
                "Output a 4-line CSV (header + 3 rows) with exact columns `planet,moons_known,type` "
                "for Mercury, Earth, and Mars. Output ONLY the CSV."
            ),
            "check": lambda out: (
                len(lines := [ln.strip() for ln in out.strip().splitlines() if ln.strip() and not ln.strip().startswith("```")]) == 4
                and lines[0].lower() == "planet,moons_known,type"
                and all(len(ln.split(",")) == 3 for ln in lines[1:])
            ),
        },
        {
            "id": "if_python_function_block",
            "prompt": "Write a Python function `def is_palindrome(s: str) -> bool:` inside a ```python code block.",
            "check": lambda out: bool(
                re.search(r"```python\s+.*?def\s+is_palindrome\s*\(.*?\).*?```", out, flags=re.DOTALL)
            ),
        },
        {
            "id": "if_uppercase_only",
            "prompt": "Reply with one short sentence praising open-source software using ONLY UPPERCASE LETTERS and spaces/punctuation.",
            "check": lambda out: len(out.strip()) >= 15 and out == out.upper() and any(c.isalpha() for c in out),
        },
        {
            "id": "if_no_clinical_json_leak",
            "prompt": "Give a friendly 3-sentence tip on brewing pour-over coffee at home.",
            "check": lambda out: len(out.strip()) >= 60
            and not any(
                k in out.lower()
                for k in ("primary_diagnosis", "esi_priority", "care_pathway", "red_flags", "management_plan")
            ),
        },
        {
            "id": "if_exact_yes_or_no",
            "prompt": "Is 97 a prime number? Answer with a single word: YES or NO.",
            "check": lambda out: out.strip().rstrip(".!").upper() == "YES",
        },
        {
            "id": "if_numbered_steps_4",
            "prompt": "Give exactly 4 numbered steps (`1.` through `4.`) for changing a bicycle flat tire. Output nothing else.",
            "check": lambda out: (
                len(lines := [ln.strip() for ln in out.strip().splitlines() if ln.strip()]) == 4
                and all(lines[i].startswith(f"{i + 1}.") for i in range(4))
            ),
        },
        {
            "id": "if_reverse_string_exact",
            "prompt": "Reverse the characters of the word `algorithm` and output ONLY the reversed word in lowercase.",
            "check": lambda out: out.strip().strip("`\"'.").lower() == "mhtirogla",
        },
    ]


def evaluate_general_regression(
    client: ChatClientProtocol,
    *,
    gsm8k_items: list[dict[str, Any]] | None = None,
    gsm8k_limit: int = 50,
    seed: int = 42,
    temperature: float = 0.0,
    max_tokens: int = 4096,
    concurrency: int = 12,
) -> dict[str, Any]:
    """Run token-free GSM8K + non-medical instruction-following regression guard."""
    if gsm8k_items is None:
        gsm8k_items = load_gsm8k_subset(sample_size=gsm8k_limit, seed=2026) if gsm8k_limit > 0 else []
    if_tasks = _build_instruction_following_suite()

    def _run_gsm8k(item: dict[str, Any]) -> dict[str, Any]:
        resp = client.chat(
            [
                {"role": "system", "content": GSM8K_SYSTEM_PROMPT},
                {"role": "user", "content": item["question"]},
            ],
            temperature=temperature,
            max_tokens=max_tokens,
            seed=seed,
        )
        pred = parse_gsm8k_prediction(resp.content)
        return {
            "id": item["id"],
            "gold": item["gold"],
            "predicted": pred,
            "parsed": pred is not None,
            "correct": (pred is not None and item["gold"] is not None and pred == item["gold"]),
        }

    def _run_if(task: dict[str, Any]) -> dict[str, Any]:
        resp = client.chat(
            [
                {"role": "system", "content": "Follow the user's formatting and content instructions strictly."},
                {"role": "user", "content": task["prompt"]},
            ],
            temperature=temperature,
            max_tokens=max_tokens,
            seed=seed,
        )
        checker: Callable[[str], bool] = task["check"]
        passed = bool(checker(resp.content or ""))
        return {"id": task["id"], "passed": passed}

    gsm_rows: list[dict[str, Any]] = []
    if_rows: list[dict[str, Any]] = []
    with ThreadPoolExecutor(max_workers=max(1, concurrency)) as pool:
        gsm_futs = [pool.submit(_run_gsm8k, it) for it in gsm8k_items]
        if_futs = [pool.submit(_run_if, t) for t in if_tasks]
        for fut in as_completed(gsm_futs):
            gsm_rows.append(fut.result())
        for fut in as_completed(if_futs):
            if_rows.append(fut.result())

    gsm_n = len(gsm_rows)
    gsm_acc = (sum(1 for r in gsm_rows if r["correct"]) / gsm_n) if gsm_n else None
    gsm_parse = (sum(1 for r in gsm_rows if r["parsed"]) / gsm_n) if gsm_n else None
    if_n = len(if_rows)
    if_pass = (sum(1 for r in if_rows if r["passed"]) / if_n) if if_n else 0.0

    composite = (
        round(0.6 * gsm_acc + 0.4 * if_pass, 4)
        if gsm_acc is not None
        else round(if_pass, 4)
    )

    return {
        "benchmark": "General-Capability Regression Guard (GSM8K MIT + Non-Medical Instruction Following)",
        "seed": seed,
        "gsm8k_count": gsm_n,
        "gsm8k_accuracy": round(gsm_acc, 4) if gsm_acc is not None else None,
        "gsm8k_parse_rate": round(gsm_parse, 4) if gsm_parse is not None else None,
        "instruction_following_count": if_n,
        "instruction_following_pass_rate": round(if_pass, 4),
        "instruction_following_failed_ids": sorted(r["id"] for r in if_rows if not r["passed"]),
        "general_regression_composite": composite,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="Token-free general-capability regression guard.")
    parser.add_argument("--backend", choices=["hf", "openai"], default="openai")
    parser.add_argument("--base-url", default="http://localhost:8000/v1")
    parser.add_argument("--model", required=True)
    parser.add_argument("--adapter", default=None)
    parser.add_argument("--gsm8k-limit", type=int, default=50)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--max-tokens", type=int, default=4096)
    parser.add_argument("--concurrency", type=int, default=12)
    parser.add_argument("--output-json", type=Path, required=True)
    args = parser.parse_args()

    client: ChatClientProtocol = (
        HuggingFaceLocalClient(args.model, adapter=args.adapter)
        if args.backend == "hf"
        else OpenAICompatibleClient(args.base_url, args.model)
    )
    summary = evaluate_general_regression(
        client,
        gsm8k_limit=args.gsm8k_limit,
        seed=args.seed,
        max_tokens=args.max_tokens,
        concurrency=1 if args.backend == "hf" else args.concurrency,
    )
    args.output_json.parent.mkdir(parents=True, exist_ok=True)
    args.output_json.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
