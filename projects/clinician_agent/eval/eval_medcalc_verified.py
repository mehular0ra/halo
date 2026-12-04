"""Deterministic token-free evaluator for MedCalc-Bench Verified (nsk7153/MedCalc-Bench-Verified, 1,100 test cases).

Benchmarks clinical calculation accuracy across 55 equation- and rule-based medical calculators
(`decimal`, `integer`, `date`, and gestational-age `(W weeks, D days)` formats) using official
`Lower Limit` / `Upper Limit` bounds — directly enabling apples-to-apples comparison against
Google Research's MedGemma 2 26B (Dec 2026) and Base Gemma 4 26B.
"""

from __future__ import annotations

import argparse
import datetime as dt
import json
import math
import re
from collections import Counter
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any

from projects.clinician_agent.eval.client import HuggingFaceLocalClient, OpenAICompatibleClient
from projects.clinician_agent.eval.eval_external_mcq import _fetch_hf_rows
from projects.clinician_agent.eval.eval_openclinician import ChatClientProtocol

MEDCALC_SYSTEM_PROMPT = (
    "You are a careful clinical physician performing quantitative medical calculations. "
    "Extract exact patient values from the note, apply the specified clinical formula or scoring rule "
    "step by step (watching units carefully), and respond ONLY with a JSON object containing:\n"
    '{"answer": <number or "MM/DD/YYYY" date or "W weeks, D days" for gestational age>, '
    '"units": "<unit or score>", "brief_steps": "<1-2 sentence calculation summary>"}'
)

# Boundary-guarded numeric token: ignores digits/hyphens embedded in identifiers (e.g., CURB-65, FIB-4, CHA2DS2-VASc)
# while matching integers, comma-grouped numbers, leading-dot decimals, negatives, and scientific notation.
_NUM_RE = re.compile(
    r"(?<![A-Za-z0-9_.-])-?(?:\d+(?:,\d{3})*(?:\.\d+)?|\.\d+)(?:[eE][+-]?\d+)?"
)
_DATE_MDY_RE = re.compile(r"\b(\d{1,2})[/-](\d{1,2})[/-](\d{4})\b")
_DATE_ISO_RE = re.compile(r"\b(\d{4})-(\d{1,2})-(\d{1,2})\b")
_MONTH_PATTERN = (
    r"(?:Jan(?:uary)?|Feb(?:ruary)?|Mar(?:ch)?|Apr(?:il)?|May|Jun(?:e)?|"
    r"Jul(?:y)?|Aug(?:ust)?|Sep(?:t(?:ember)?)?|Oct(?:ober)?|Nov(?:ember)?|Dec(?:ember)?)\.?"
)
_DATE_MONTH_RE = re.compile(
    rf"\b({_MONTH_PATTERN}\s+\d{{1,2}},?\s+\d{{4}}|\d{{1,2}}\s+{_MONTH_PATTERN},?\s+\d{{4}})\b",
    flags=re.IGNORECASE,
)
_GA_TUPLE_RE = re.compile(
    r"[\(\[]\s*['\"]?(\d+)\s*weeks?['\"]?\s*,\s*['\"]?(\d+)\s*days?['\"]?\s*[\)\]]",
    flags=re.IGNORECASE,
)
_GA_RE = re.compile(
    r"\b(\d+)\s*weeks?(?:\s*(?:,\s*and\b|,|\band\b|\+|/)?\s*(\d+)\s*days?)?\b",
    flags=re.IGNORECASE,
)
_GA_SHORT_RE = re.compile(
    r"\b(\d+)\s*w\s*(?:[,+/\s]\s*(\d+)\s*d)\b",
    flags=re.IGNORECASE,
)
_GA_DAYS_ONLY_RE = re.compile(r"\b(\d+)\s*days?\b", flags=re.IGNORECASE)


def _clean_cell(value: Any) -> str:
    """Convert a dataset cell to stripped string, treating None/NaN as empty while preserving 0."""
    if value is None:
        return ""
    if isinstance(value, float) and math.isnan(value):
        return ""
    text = str(value).strip()
    return "" if text.lower() in ("none", "nan") else text


def load_medcalc_verified_items(*, limit: int | None = None) -> list[dict[str, Any]]:
    """Load public MedCalc-Bench Verified test split (1,100 cases, CC-BY-SA-4.0, token-free)."""
    raw = _fetch_hf_rows("nsk7153/MedCalc-Bench-Verified", "default", "test", limit=limit)
    items: list[dict[str, Any]] = []
    for row in raw:
        items.append(
            {
                "row_number": row.get("Row Number"),
                "calculator_id": row.get("Calculator ID"),
                "calculator_name": _clean_cell(row.get("Calculator Name")),
                "category": _clean_cell(row.get("Category")),
                "output_type": _clean_cell(row.get("Output Type")).lower(),
                "patient_note": _clean_cell(row.get("Patient Note")),
                "question": _clean_cell(row.get("Question")),
                "ground_truth": _clean_cell(row.get("Ground Truth Answer")),
                "lower_limit": _clean_cell(row.get("Lower Limit")),
                "upper_limit": _clean_cell(row.get("Upper Limit")),
            }
        )
    return items


def _format_json_answer(val: Any) -> str:
    if isinstance(val, (list, tuple)):
        return ", ".join(str(x).strip() for x in val if x is not None).strip()
    return str(val).strip()


def _extract_answer_field(raw_text: str) -> tuple[str, bool]:
    """Extract the model's answer string and whether it came from a structured JSON `answer` field."""
    if not raw_text or not raw_text.strip():
        return "", False

    decoder = json.JSONDecoder()
    found_answers: list[str] = []

    def _scan_text(blob: str) -> None:
        pos = 0
        while True:
            idx = blob.find("{", pos)
            if idx == -1:
                break
            try:
                obj, end = decoder.raw_decode(blob, idx)
            except json.JSONDecodeError:
                pos = idx + 1
                continue
            if isinstance(obj, dict) and "answer" in obj and obj["answer"] is not None and not isinstance(obj["answer"], bool):
                found_answers.append(_format_json_answer(obj["answer"]))
            pos = max(end, idx + 1)

    for block in re.findall(r"```(?:json)?\s*(.*?)\s*```", raw_text, flags=re.DOTALL | re.IGNORECASE):
        _scan_text(block)
    if found_answers:
        return found_answers[-1], True

    _scan_text(raw_text)
    if found_answers:
        return found_answers[-1], True

    return raw_text.strip(), False


def _parse_date_mdy(text: str, *, prefer_last: bool = False) -> dt.date | None:
    """Extract a calendar date from ``text``, selecting first or last valid date by character position."""
    matches: list[tuple[int, dt.date]] = []

    for m in _DATE_ISO_RE.finditer(text):
        try:
            matches.append((m.end(), dt.date(int(m.group(1)), int(m.group(2)), int(m.group(3)))))
        except ValueError:
            continue

    for m in _DATE_MDY_RE.finditer(text):
        try:
            matches.append((m.end(), dt.date(int(m.group(3)), int(m.group(1)), int(m.group(2)))))
        except ValueError:
            continue

    for m in _DATE_MONTH_RE.finditer(text):
        cand = re.sub(r"\bSept\.?", "Sep", m.group(1), flags=re.IGNORECASE)
        cand = re.sub(r"\.(?=\s)", "", cand)
        cand = re.sub(r"\s+", " ", cand).strip()
        for fmt in (
            "%B %d, %Y",
            "%b %d, %Y",
            "%B %d %Y",
            "%b %d %Y",
            "%d %B %Y",
            "%d %b %Y",
            "%d %B, %Y",
            "%d %b, %Y",
        ):
            try:
                matches.append((m.end(), dt.datetime.strptime(cand, fmt).date()))
                break
            except ValueError:
                continue

    if not matches:
        return None
    matches.sort(key=lambda pair: pair[0])
    return matches[-1][1] if prefer_last else matches[0][1]


def _parse_gestational_age_days(text: str, *, prefer_last: bool = False) -> int | None:
    """Extract gestational age in total days, selecting first or last mention by character position."""
    matches: list[tuple[int, int]] = []
    used_spans: list[tuple[int, int]] = []

    def _overlaps(start: int, end: int) -> bool:
        return any(not (end <= s or start >= e) for s, e in used_spans)

    for m in _GA_TUPLE_RE.finditer(text):
        matches.append((m.end(), int(m.group(1)) * 7 + int(m.group(2))))
        used_spans.append(m.span())

    for m in _GA_RE.finditer(text):
        if _overlaps(*m.span()):
            continue
        w = int(m.group(1))
        d = int(m.group(2)) if m.group(2) is not None else 0
        matches.append((m.end(), w * 7 + d))
        used_spans.append(m.span())

    for m in _GA_SHORT_RE.finditer(text):
        if _overlaps(*m.span()):
            continue
        matches.append((m.end(), int(m.group(1)) * 7 + int(m.group(2))))
        used_spans.append(m.span())

    if not matches:
        for m in _GA_DAYS_ONLY_RE.finditer(text):
            matches.append((m.end(), int(m.group(1))))

    if not matches:
        return None
    matches.sort(key=lambda pair: pair[0])
    return matches[-1][1] if prefer_last else matches[0][1]


def _normalize_numeric_text(text: str) -> str:
    return text.replace("\u2212", "-").replace("\u2013", "-")


def grade_medcalc_prediction(raw_text: str, item: dict[str, Any]) -> tuple[bool, bool, str]:
    """Return ``(correct, parsed, extracted_str)`` using official MedCalc-Bench Verified bounds."""
    extracted, from_json = _extract_answer_field(raw_text)
    if not extracted:
        return False, False, ""

    out_type = _clean_cell(item.get("output_type")).lower()
    gt_raw = _clean_cell(item.get("ground_truth"))
    lo_raw = _clean_cell(item.get("lower_limit"))
    hi_raw = _clean_cell(item.get("upper_limit"))
    prefer_last = not from_json

    if out_type == "date":
        if "week" in gt_raw.lower():
            gt_days = _parse_gestational_age_days(gt_raw, prefer_last=False)
            pred_days = _parse_gestational_age_days(extracted, prefer_last=prefer_last)
            if pred_days is None or gt_days is None:
                return False, False, extracted
            return pred_days == gt_days, True, f"{pred_days // 7}w {pred_days % 7}d"
        gt_d = _parse_date_mdy(gt_raw, prefer_last=False)
        pred_d = _parse_date_mdy(extracted, prefer_last=prefer_last)
        if pred_d is None or gt_d is None:
            return False, False, extracted
        return pred_d == gt_d, True, pred_d.strftime("%m/%d/%Y")

    norm_extracted = _normalize_numeric_text(extracted)
    nums = _NUM_RE.findall(norm_extracted)
    if not nums:
        return False, False, extracted

    try:
        chosen_num = nums[-1] if prefer_last else nums[0]
        pred_val = float(chosen_num.replace(",", ""))
        lo_val = float(lo_raw.replace(",", "")) if lo_raw else float(gt_raw.replace(",", ""))
        hi_val = float(hi_raw.replace(",", "")) if hi_raw else float(gt_raw.replace(",", ""))
    except ValueError:
        return False, False, extracted

    if not (math.isfinite(pred_val) and math.isfinite(lo_val) and math.isfinite(hi_val)):
        return False, False, extracted

    lo_b, hi_b = (lo_val, hi_val) if lo_val <= hi_val else (hi_val, lo_val)
    in_bounds = (lo_b - 1e-6) <= pred_val <= (hi_b + 1e-6)
    bounds_are_int = abs(lo_b - round(lo_b)) <= 1e-6 and abs(hi_b - round(hi_b)) <= 1e-6
    if out_type == "integer" and bounds_are_int:
        correct = in_bounds and abs(pred_val - round(pred_val)) <= 1e-6
    else:
        correct = in_bounds
    return bool(correct), True, str(pred_val)


def evaluate_medcalc_verified(
    client: ChatClientProtocol,
    items: list[dict[str, Any]],
    *,
    seed: int = 42,
    temperature: float = 0.0,
    max_tokens: int = 4608,
    concurrency: int = 16,
) -> dict[str, Any]:
    """Run MedCalc-Bench Verified evaluation deterministically across all items."""

    def _eval_one(item: dict[str, Any]) -> tuple[str, str, bool, bool, bool]:
        user_msg = (
            f"Patient Note:\n{item['patient_note']}\n\n"
            f"Calculation Question:\n{item['question']}\n\n"
            "Return ONLY the JSON object with keys `answer`, `units`, and `brief_steps`."
        )
        resp = client.chat(
            [
                {"role": "system", "content": MEDCALC_SYSTEM_PROMPT},
                {"role": "user", "content": user_msg},
            ],
            temperature=temperature,
            max_tokens=max_tokens,
            seed=seed,
        )
        nonempty = bool(resp.content and resp.content.strip())
        ok, parsed, _ = grade_medcalc_prediction(resp.content, item)
        return item["category"], item["output_type"], ok, parsed, nonempty

    correct_total = 0
    parsed_total = 0
    nonempty_total = 0
    cat_total: Counter[str] = Counter()
    cat_correct: Counter[str] = Counter()
    type_total: Counter[str] = Counter()
    type_correct: Counter[str] = Counter()

    if concurrency <= 1:
        results = [_eval_one(it) for it in items]
    else:
        results = []
        with ThreadPoolExecutor(max_workers=concurrency) as pool:
            futs = [pool.submit(_eval_one, it) for it in items]
            for fut in as_completed(futs):
                results.append(fut.result())

    for cat, otype, ok, parsed, nonempty in results:
        cat_total[cat] += 1
        type_total[otype] += 1
        if ok:
            correct_total += 1
            cat_correct[cat] += 1
            type_correct[otype] += 1
        if parsed:
            parsed_total += 1
        if nonempty:
            nonempty_total += 1

    n = max(1, len(items))
    by_category = {
        cat: {
            "count": cnt,
            "accuracy": round(cat_correct[cat] / max(1, cnt), 4),
        }
        for cat, cnt in sorted(cat_total.items())
    }
    by_output_type = {
        otype: {
            "count": cnt,
            "accuracy": round(type_correct[otype] / max(1, cnt), 4),
        }
        for otype, cnt in sorted(type_total.items())
    }
    return {
        "benchmark": "MedCalc-Bench Verified (nsk7153/MedCalc-Bench-Verified, CC-BY-SA-4.0)",
        "count": len(items),
        "accuracy": round(correct_total / n, 4),
        "parse_rate": round(parsed_total / n, 4),
        "nonempty_rate": round(nonempty_total / n, 4),
        "by_output_type": by_output_type,
        "by_category": by_category,
        "seed": seed,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="Evaluate a model on MedCalc-Bench Verified (1,100 cases).")
    parser.add_argument("--backend", choices=["hf", "openai"], default="openai")
    parser.add_argument("--base-url", default="http://localhost:8000/v1")
    parser.add_argument("--model", required=True)
    parser.add_argument("--adapter", default=None)
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--temperature", type=float, default=0.0)
    parser.add_argument("--max-tokens", type=int, default=4608)
    parser.add_argument("--thinking-token-budget", type=int, default=3072)
    parser.add_argument("--concurrency", type=int, default=32)
    parser.add_argument("--output-json", type=Path, required=True)
    args = parser.parse_args()

    budget = args.thinking_token_budget if args.thinking_token_budget > 0 else None
    client: ChatClientProtocol = (
        HuggingFaceLocalClient(args.model, adapter=args.adapter, thinking_token_budget=budget)
        if args.backend == "hf"
        else OpenAICompatibleClient(args.base_url, args.model, thinking_token_budget=budget)
    )
    items = load_medcalc_verified_items(limit=args.limit)
    res = evaluate_medcalc_verified(
        client,
        items,
        seed=args.seed,
        temperature=args.temperature,
        max_tokens=args.max_tokens,
        concurrency=1 if args.backend == "hf" else args.concurrency,
    )
    args.output_json.parent.mkdir(parents=True, exist_ok=True)
    args.output_json.write_text(json.dumps(res, indent=2), encoding="utf-8")
    print(json.dumps(res, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
