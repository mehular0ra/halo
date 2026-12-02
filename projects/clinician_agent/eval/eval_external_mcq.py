"""Token-free deterministic MCQ evaluators for DiagnosisArena (ACL 2026) and MedXpertQA-Text (MIT).

Supports both HuggingFace ``datasets.load_dataset`` (inside Halo's Docker image) and zero-dependency
HuggingFace Datasets Server pagination with exponential backoff (for bare CPU hosts without ``datasets``).
"""

from __future__ import annotations

import argparse
import json
import re
import time
import urllib.error
import urllib.parse
import urllib.request
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any

from projects.clinician_agent.eval.client import HuggingFaceLocalClient, OpenAICompatibleClient
from projects.clinician_agent.eval.eval_openclinician import ChatClientProtocol


def _fetch_hf_rows(
    dataset: str,
    config: str,
    split: str,
    *,
    limit: int | None = None,
    max_retries: int = 4,
) -> list[dict[str, Any]]:
    try:
        from datasets import load_dataset  # type: ignore[import-not-found]
    except ImportError:
        load_dataset = None

    if load_dataset is not None:
        ds = load_dataset(dataset, config, split=split)
        if limit is not None:
            ds = ds.select(range(min(limit, len(ds))))
        return [dict(row) for row in ds]

    rows: list[dict[str, Any]] = []
    offset = 0
    page_size = 100
    while True:
        take = page_size if limit is None else min(page_size, limit - len(rows))
        if take <= 0:
            break
        q = urllib.parse.urlencode(
            {"dataset": dataset, "config": config, "split": split, "offset": offset, "length": take}
        )
        url = f"https://datasets-server.huggingface.co/rows?{q}"
        payload: dict[str, Any] | None = None
        last_err: Exception | None = None
        for attempt in range(max_retries + 1):
            req = urllib.request.Request(url, headers={"User-Agent": "OpenClinician-Eval/1.0"})
            try:
                with urllib.request.urlopen(req, timeout=30) as resp:
                    payload = json.loads(resp.read().decode("utf-8"))
                break
            except (urllib.error.HTTPError, urllib.error.URLError, TimeoutError, json.JSONDecodeError) as exc:
                last_err = exc
                if isinstance(exc, urllib.error.HTTPError) and exc.code in (400, 401, 403, 404):
                    raise
                if attempt < max_retries:
                    time.sleep(min(12.0, 1.5 * (2**attempt)))
        if payload is None:
            raise RuntimeError(f"Failed fetching HF rows from {url}: {last_err}")

        batch = payload.get("rows") or []
        if not batch:
            break
        for item in batch:
            rows.append(dict(item["row"]))
        offset += len(batch)
        if len(batch) < take:
            break
    return rows


def load_diagnosis_arena(limit: int | None = None) -> list[dict[str, Any]]:
    raw = _fetch_hf_rows("shzyk/DiagnosisArena", "default", "test", limit=limit)
    items: list[dict[str, Any]] = []
    for r in raw:
        opts = r.get("Options") or {}
        if isinstance(opts, str):
            opts = json.loads(opts)
        stem = (
            f"Case Information:\n{r.get('Case Information', '')}\n\n"
            f"Physical Examination:\n{r.get('Physical Examination', '')}\n\n"
            f"Diagnostic Tests:\n{r.get('Diagnostic Tests', '')}"
        ).strip()
        items.append(
            {
                "id": str(r.get("id", "")),
                "stem": stem,
                "options": {str(k).upper(): str(v) for k, v in opts.items()},
                "label": str(r.get("Right Option", "")).strip().upper(),
                "category": "diagnosis_arena",
            }
        )
    return items


def load_medxpertqa_text(limit: int | None = None, split: str = "test") -> list[dict[str, Any]]:
    raw = _fetch_hf_rows("TsinghuaC3I/MedXpertQA", "Text", split, limit=limit)
    items: list[dict[str, Any]] = []
    for r in raw:
        opts = r.get("options") or {}
        if isinstance(opts, str):
            opts = json.loads(opts)
        items.append(
            {
                "id": str(r.get("id", "")),
                "stem": str(r.get("question", "")).strip(),
                "options": {str(k).upper(): str(v) for k, v in opts.items()},
                "label": str(r.get("label", "")).strip().upper(),
                "category": str(r.get("medical_task") or r.get("body_system") or "general"),
            }
        )
    return items


def parse_mcq_choice(raw_text: str, valid_letters: set[str]) -> str | None:
    """Parse an exact option letter from JSON or LAST explicit answer tag; returns None when unparseable."""
    if not raw_text or not raw_text.strip():
        return None
    fenced = re.findall(r"```(?:json)?\s*(\{.*?\})\s*```", raw_text, flags=re.DOTALL | re.IGNORECASE)
    json_str = fenced[-1] if fenced else None
    if json_str is None:
        s, e = raw_text.find("{"), raw_text.rfind("}")
        if s != -1 and e > s:
            json_str = raw_text[s : e + 1]
    if json_str is not None:
        try:
            payload = json.loads(json_str)
            if isinstance(payload, dict):
                for key in ("answer", "choice", "option"):
                    val = payload.get(key)
                    if isinstance(val, str) and val.strip().upper() in valid_letters:
                        return val.strip().upper()
        except json.JSONDecodeError:
            pass

    letter_group = "".join(sorted(valid_letters))
    matches = re.findall(
        rf"\b(?:final\s+answer|answer|choice|option)\s*(?:is|:)\s*\(?([{letter_group}])\)?\b",
        raw_text,
        flags=re.IGNORECASE,
    )
    if matches:
        return matches[-1].upper()
    stripped = raw_text.strip().upper().rstrip(".")
    if stripped in valid_letters:
        return stripped
    return None


def evaluate_mcq_benchmark(
    client: ChatClientProtocol,
    items: list[dict[str, Any]],
    *,
    benchmark_name: str,
    seed: int = 42,
    temperature: float = 0.0,
    max_tokens: int = 4096,
    concurrency: int = 16,
) -> dict[str, Any]:
    sys_prompt = (
        "You are an expert board-certified physician solving a challenging clinical diagnostic case. "
        "Reason systematically through the clinical findings and respond with a JSON object: "
        '{"answer": "<OPTION_LETTER>", "rationale": "<concise clinical reasoning>"}.'
    )

    def _run_one(item: dict[str, Any]) -> dict[str, Any]:
        opts = item["options"]
        valid = set(opts.keys())
        opt_lines = "\n".join(f"{k}. {v}" for k, v in sorted(opts.items()))
        prompt = f"{item['stem']}\n\nOptions:\n{opt_lines}\n\nReturn JSON with the single best option letter."
        resp = client.chat(
            [{"role": "system", "content": sys_prompt}, {"role": "user", "content": prompt}],
            temperature=temperature,
            max_tokens=max_tokens,
            seed=seed,
        )
        pred = parse_mcq_choice(resp.content, valid)
        return {
            "id": item["id"],
            "category": item["category"],
            "label": item["label"],
            "predicted": pred,
            "correct": pred == item["label"],
            "parsed": pred is not None,
        }

    results: list[dict[str, Any]] = []
    with ThreadPoolExecutor(max_workers=max(1, concurrency)) as pool:
        futs = [pool.submit(_run_one, it) for it in items]
        for fut in as_completed(futs):
            results.append(fut.result())

    total = len(results)
    correct = sum(1 for r in results if r["correct"])
    parsed = sum(1 for r in results if r["parsed"])
    by_cat: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for r in results:
        by_cat[str(r["category"])].append(r)

    cat_acc = {
        cat: {
            "count": len(rows),
            "accuracy": round(sum(1 for r in rows if r["correct"]) / len(rows), 4),
        }
        for cat, rows in sorted(by_cat.items())
    }
    return {
        "benchmark": benchmark_name,
        "count": total,
        "seed": seed,
        "accuracy": round(correct / total, 4) if total else 0.0,
        "parse_rate": round(parsed / total, 4) if total else 0.0,
        "by_category": cat_acc,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="Evaluate on DiagnosisArena (ACL 2026) or MedXpertQA-Text (MIT).")
    parser.add_argument("--benchmark", choices=["diagnosis_arena", "medxpertqa_text"], required=True)
    parser.add_argument("--backend", choices=["hf", "openai"], default="openai")
    parser.add_argument("--base-url", default="http://localhost:8000/v1")
    parser.add_argument("--model", required=True)
    parser.add_argument("--adapter", default=None)
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--max-tokens", type=int, default=4096)
    parser.add_argument("--concurrency", type=int, default=16)
    parser.add_argument("--output-json", type=Path, required=True)
    args = parser.parse_args()

    if args.benchmark == "diagnosis_arena":
        items = load_diagnosis_arena(limit=args.limit)
        bname = "DiagnosisArena (ACL 2026, shzyk/DiagnosisArena)"
    else:
        items = load_medxpertqa_text(limit=args.limit)
        bname = "MedXpertQA-Text (TsinghuaC3I/MedXpertQA)"

    client: ChatClientProtocol = (
        HuggingFaceLocalClient(args.model, adapter=args.adapter)
        if args.backend == "hf"
        else OpenAICompatibleClient(args.base_url, args.model)
    )
    summary = evaluate_mcq_benchmark(
        client,
        items,
        benchmark_name=bname,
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
