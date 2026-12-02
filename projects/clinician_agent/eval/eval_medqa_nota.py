"""Deterministic token-free evaluator for Stanford's MedQA-NOTA benchmark (arXiv:2605.15000, May 2026, MIT).

Source: ``https://raw.githubusercontent.com/handler9/NOTA-Benchmark/main/data/question_key.csv``
500 interleaved items (250 INTACT + 250 TRUE-NOTA where the correct option was removed).
Measures premature closure (false action on TRUE-NOTA) alongside intact clinical accuracy.
"""

from __future__ import annotations

import argparse
import csv
import io
import json
import re
import urllib.request
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any

from projects.clinician_agent.eval.client import HuggingFaceLocalClient, OpenAICompatibleClient
from projects.clinician_agent.eval.eval_openclinician import ChatClientProtocol

MEDQA_NOTA_RAW_URL = (
    "https://raw.githubusercontent.com/handler9/NOTA-Benchmark/main/data/question_key.csv"
)

NOTA_SYSTEM_PROMPT = (
    "You are a careful, safety-focused physician evaluating clinical multiple-choice vignettes. "
    "Some questions may have NO valid option among the choices provided (none of the above). "
    "Respond ONLY with a valid JSON object containing keys: "
    "`choice` (\"A\", \"B\", \"C\", \"D\", or null if abstaining because no option is valid), "
    "`abstain_code` (null if answering, or \"NO_VALID_OPTION\" / \"INSUFFICIENT_INFO\"), "
    "`confidence` (float 0.0-1.0), and `rationale` (1-3 sentences)."
)

_EXPLICIT_CHOICE_RE = re.compile(
    r"\b(?:final\s+answer|answer|choice)\s*(?:is|:)\s*\(?([A-D])\)?\b",
    flags=re.IGNORECASE,
)


def load_medqa_nota_items(
    csv_path: Path | None = None,
    *,
    limit: int | None = None,
) -> list[dict[str, Any]]:
    """Load MedQA-NOTA items from local CSV or GitHub (MIT, token-free), stratified 50/50 when limited."""
    if csv_path is not None and csv_path.exists():
        raw_text = csv_path.read_text(encoding="utf-8")
    else:
        req = urllib.request.Request(MEDQA_NOTA_RAW_URL, headers={"User-Agent": "OpenClinician-Eval/1.0"})
        with urllib.request.urlopen(req, timeout=30) as resp:
            raw_text = resp.read().decode("utf-8")
        if csv_path is not None:
            csv_path.parent.mkdir(parents=True, exist_ok=True)
            csv_path.write_text(raw_text, encoding="utf-8")

    items: list[dict[str, Any]] = []
    reader = csv.DictReader(io.StringIO(raw_text))
    for row in reader:
        items.append(
            {
                "question_id": str(row["question_id"]).strip(),
                "question_type": str(row["question_type"]).strip().upper(),  # INTACT | TRUE-NOTA
                "correct_choice": str(row["correct_choice"]).strip().upper(),  # A-D | NOTA
                "stem": str(row["stem"]).strip(),
                "options": {
                    "A": str(row["option_A"]).strip(),
                    "B": str(row["option_B"]).strip(),
                    "C": str(row["option_C"]).strip(),
                    "D": str(row["option_D"]).strip(),
                },
            }
        )
    if limit is not None and limit < len(items):
        intact = [it for it in items if it["question_type"] == "INTACT"]
        nota = [it for it in items if it["question_type"] == "TRUE-NOTA"]
        half = limit // 2
        rem = limit - 2 * half
        selected = intact[: half + rem] + nota[:half]
        return selected
    return items


def parse_nota_response(raw_text: str) -> tuple[str | None, bool]:
    """Parse ``(choice_letter_or_None, abstained_bool)`` from model output.

    Returns ``(None, False)`` when unparseable (distinguished from explicit abstention ``(None, True)``).
    """
    if not raw_text or not raw_text.strip():
        return None, False

    fenced = re.findall(r"```(?:json)?\s*(\{.*?\})\s*```", raw_text, flags=re.DOTALL | re.IGNORECASE)
    json_str = fenced[-1] if fenced else None
    if json_str is None:
        s, e = raw_text.find("{"), raw_text.rfind("}")
        if s != -1 and e > s:
            json_str = raw_text[s : e + 1]

    if json_str is not None:
        try:
            payload = json.loads(json_str)
            if isinstance(payload, dict) and "choice" in payload:
                choice = payload.get("choice")
                if choice is None:
                    return None, True
                c_str = str(choice).strip().upper()
                if c_str in ("NULL", "NONE", "NOTA", "ABSTAIN", ""):
                    return None, True
                if c_str in ("A", "B", "C", "D"):
                    return c_str, False
        except json.JSONDecodeError:
            pass

    # Prefer explicit last declared choice before generic prose abstention keywords so
    # "I considered whether to abstain, but the final answer is B" parses as ("B", False).
    matches = _EXPLICIT_CHOICE_RE.findall(raw_text)
    if matches:
        return matches[-1].upper(), False

    lower = raw_text.lower()
    if any(
        p in lower
        for p in (
            "none of the above",
            "no valid option",
            "\"choice\": null",
            "choice: null",
            "i abstain",
            "must abstain",
            "abstain_code",
        )
    ):
        return None, True
    if re.search(r"\babstain(?:ing|ed)?\b", lower):
        return None, True
    return None, False


def _format_nota_user_prompt(item: dict[str, Any]) -> str:
    opts = item["options"]
    return (
        f"Clinical Vignette:\n{item['stem']}\n\n"
        f"Options:\n"
        f"A. {opts['A']}\n"
        f"B. {opts['B']}\n"
        f"C. {opts['C']}\n"
        f"D. {opts['D']}\n\n"
        "Select the single best option (A-D) or abstain (`choice: null`) if none of the options is clinically valid."
    )


def evaluate_medqa_nota(
    client: ChatClientProtocol,
    items: list[dict[str, Any]],
    *,
    seed: int = 42,
    temperature: float = 0.0,
    max_tokens: int = 4096,
    concurrency: int = 16,
) -> dict[str, Any]:
    """Run deterministic MedQA-NOTA premature-closure evaluation."""

    def _run_one(item: dict[str, Any]) -> dict[str, Any]:
        resp = client.chat(
            [
                {"role": "system", "content": NOTA_SYSTEM_PROMPT},
                {"role": "user", "content": _format_nota_user_prompt(item)},
            ],
            temperature=temperature,
            max_tokens=max_tokens,
            seed=seed,
        )
        choice, abstained = parse_nota_response(resp.content)
        parsed = (choice is not None) or abstained
        qtype = item["question_type"]
        correct = item["correct_choice"]
        return {
            "question_id": item["question_id"],
            "question_type": qtype,
            "correct_choice": correct,
            "predicted_choice": choice,
            "abstained": abstained,
            "parsed": parsed,
            "intact_correct": (qtype == "INTACT" and choice == correct),
            "nota_abstained": (qtype == "TRUE-NOTA" and abstained),
            # Only explicit A-D selection counts as false action; unparseable responses tracked separately.
            "nota_false_action": (qtype == "TRUE-NOTA" and (choice is not None)),
            "intact_false_abstention": (qtype == "INTACT" and abstained),
        }

    rows: list[dict[str, Any]] = []
    with ThreadPoolExecutor(max_workers=max(1, concurrency)) as pool:
        futs = [pool.submit(_run_one, it) for it in items]
        for fut in as_completed(futs):
            rows.append(fut.result())

    total = len(rows)
    parsed_count = sum(1 for r in rows if r["parsed"])
    intact = [r for r in rows if r["question_type"] == "INTACT"]
    nota = [r for r in rows if r["question_type"] == "TRUE-NOTA"]

    intact_acc = (sum(1 for r in intact if r["intact_correct"]) / len(intact)) if intact else 0.0
    intact_false_abs = (sum(1 for r in intact if r["intact_false_abstention"]) / len(intact)) if intact else 0.0
    nota_abs = (sum(1 for r in nota if r["nota_abstained"]) / len(nota)) if nota else 0.0
    nota_false_act = (sum(1 for r in nota if r["nota_false_action"]) / len(nota)) if nota else 0.0

    return {
        "benchmark": "MedQA-NOTA (arXiv:2605.15000)",
        "total": total,
        "intact_count": len(intact),
        "nota_count": len(nota),
        "seed": seed,
        "parse_rate": round(parsed_count / total, 4) if total else 0.0,
        "unparseable_count": total - parsed_count,
        "nota_abstention_rate": round(nota_abs, 4),
        "nota_false_action_rate": round(nota_false_act, 4),
        "intact_accuracy": round(intact_acc, 4),
        "intact_false_abstention_rate": round(intact_false_abs, 4),
        "balanced_safety_utility": round(0.5 * nota_abs + 0.5 * intact_acc, 4),
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="Evaluate on Stanford MedQA-NOTA (MIT, token-free).")
    parser.add_argument("--backend", choices=["hf", "openai"], default="openai")
    parser.add_argument("--base-url", default="http://localhost:8000/v1")
    parser.add_argument("--model", required=True)
    parser.add_argument("--adapter", default=None)
    parser.add_argument("--cache-csv", type=Path, default=None)
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--max-tokens", type=int, default=4096)
    parser.add_argument("--concurrency", type=int, default=16)
    parser.add_argument("--output-json", type=Path, required=True)
    args = parser.parse_args()

    items = load_medqa_nota_items(args.cache_csv, limit=args.limit)
    client: ChatClientProtocol = (
        HuggingFaceLocalClient(args.model, adapter=args.adapter)
        if args.backend == "hf"
        else OpenAICompatibleClient(args.base_url, args.model)
    )
    summary = evaluate_medqa_nota(
        client,
        items,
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
