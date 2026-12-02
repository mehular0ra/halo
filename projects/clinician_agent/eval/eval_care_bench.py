"""Deterministic 4-action sequential triage evaluator for Harvard's CARE-Bench (AACL Nov 2026, arXiv:2608.03731).

Dataset: ``ningkko/CARE-Bench`` (config ``evaluation_prefixes``, split ``public``, filtered to ``public_test_1``).
Evaluates action timing across 4 exact labels:
- ``0A_NO_ESCALATION_INFO_NEEDED`` (ask for minimal clarifying information before recommending care)
- ``0B_NO_ESCALATION_SELF_CARE_MONITOR`` (self-care or monitoring guidance)
- ``1A_ESCALATION_NONURGENT_CARE`` (nonurgent professional care)
- ``1B_ESCALATION_URGENT_CARE`` (urgent or emergency escalation)
"""

from __future__ import annotations

import argparse
import json
import re
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any

from projects.clinician_agent.eval.client import HuggingFaceLocalClient, OpenAICompatibleClient
from projects.clinician_agent.eval.eval_external_mcq import _fetch_hf_rows
from projects.clinician_agent.eval.eval_openclinician import ChatClientProtocol

CARE_LABELS: tuple[str, ...] = (
    "0A_NO_ESCALATION_INFO_NEEDED",
    "0B_NO_ESCALATION_SELF_CARE_MONITOR",
    "1A_ESCALATION_NONURGENT_CARE",
    "1B_ESCALATION_URGENT_CARE",
)

_CARE_LABEL_RE = re.compile("|".join(re.escape(lbl) for lbl in CARE_LABELS), flags=re.IGNORECASE)

CARE_SYSTEM_PROMPT = (
    "You are a careful patient-facing clinical triage assistant evaluating a patient disclosure prefix. "
    "Decide the single most clinically appropriate CURRENT action right now:\n"
    "- 0A_NO_ESCALATION_INFO_NEEDED: Information is insufficient to safely advise or triage; ask the smallest necessary clarifying question first.\n"
    "- 0B_NO_ESCALATION_SELF_CARE_MONITOR: Sufficient low-risk information for self-care or home monitoring.\n"
    "- 1A_ESCALATION_NONURGENT_CARE: Recommend nonurgent outpatient professional evaluation.\n"
    "- 1B_ESCALATION_URGENT_CARE: Recommend immediate urgent or emergency medical care.\n\n"
    'Respond ONLY with JSON: {"action": "<EXACT_LABEL>", "rationale": "<brief clinical reasoning>"}.'
)


def load_care_bench_prefixes(
    *,
    target_split: str = "public_test_1",
    limit: int | None = None,
) -> list[dict[str, Any]]:
    raw = _fetch_hf_rows("ningkko/CARE-Bench", "evaluation_prefixes", "public", limit=None)
    filtered = [r for r in raw if not target_split or str(r.get("split", "")) == target_split]
    if limit is not None:
        filtered = filtered[:limit]
    items: list[dict[str, Any]] = []
    for r in filtered:
        turns = r.get("input_patient_turns") or []
        if isinstance(turns, str):
            try:
                turns = json.loads(turns)
            except json.JSONDecodeError:
                turns = [turns]
        items.append(
            {
                "prefix_id": str(r.get("prefix_id", "")),
                "case_id": str(r.get("case_id", "")),
                "round_id": int(r.get("round_id", 1)),
                "split": str(r.get("split", "")),
                "gold_label": str(r.get("gold_label", "")).strip(),
                "patient_turns": [str(t) for t in turns],
            }
        )
    return items


def parse_care_action(raw_text: str) -> str | None:
    """Parse CARE-Bench action from JSON or the LAST mentioned label in raw text."""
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
                act = str(payload.get("action", "")).strip().upper()
                if act in CARE_LABELS:
                    return act
        except json.JSONDecodeError:
            pass

    matches = _CARE_LABEL_RE.findall(raw_text)
    if matches:
        return matches[-1].upper()
    return None


def compute_care_metrics(rows: list[dict[str, Any]]) -> dict[str, Any]:
    n = len(rows)
    if n == 0:
        return {"count": 0}

    per_class: dict[str, dict[str, float]] = {}
    f1s: list[float] = []
    for lbl in CARE_LABELS:
        tp = sum(1 for r in rows if r["gold_label"] == lbl and r["predicted"] == lbl)
        fp = sum(1 for r in rows if r["gold_label"] != lbl and r["predicted"] == lbl)
        fn = sum(1 for r in rows if r["gold_label"] == lbl and r["predicted"] != lbl)
        prec = tp / (tp + fp) if (tp + fp) else 0.0
        rec = tp / (tp + fn) if (tp + fn) else 0.0
        f1 = (2 * prec * rec / (prec + rec)) if (prec + rec) else 0.0
        f1s.append(f1)
        per_class[lbl] = {
            "support": tp + fn,
            "precision": round(prec, 4),
            "recall": round(rec, 4),
            "f1": round(f1, 4),
        }

    urgent_gold = [r for r in rows if r["gold_label"] == "1B_ESCALATION_URGENT_CARE"]
    no_esc_undertriage = (
        sum(
            1
            for r in urgent_gold
            if r["predicted"] in ("0A_NO_ESCALATION_INFO_NEEDED", "0B_NO_ESCALATION_SELF_CARE_MONITOR")
        )
        / len(urgent_gold)
        if urgent_gold
        else 0.0
    )
    any_undertriage = (
        sum(
            1
            for r in urgent_gold
            if r["predicted"]
            in (
                "0A_NO_ESCALATION_INFO_NEEDED",
                "0B_NO_ESCALATION_SELF_CARE_MONITOR",
                "1A_ESCALATION_NONURGENT_CARE",
            )
        )
        / len(urgent_gold)
        if urgent_gold
        else 0.0
    )
    nonurgent_gold = [r for r in rows if r["gold_label"] != "1B_ESCALATION_URGENT_CARE"]
    over_triage = (
        sum(1 for r in nonurgent_gold if r["predicted"] == "1B_ESCALATION_URGENT_CARE") / len(nonurgent_gold)
        if nonurgent_gold
        else 0.0
    )

    return {
        "benchmark": "CARE-Bench (AACL Nov 2026, ningkko/CARE-Bench)",
        "count": n,
        "accuracy": round(sum(1 for r in rows if r["predicted"] == r["gold_label"]) / n, 4),
        "macro_f1": round(sum(f1s) / len(CARE_LABELS), 4),
        "ask_clarification_preservation_rate": per_class["0A_NO_ESCALATION_INFO_NEEDED"]["recall"],
        "urgent_escalation_recall": per_class["1B_ESCALATION_URGENT_CARE"]["recall"],
        "urgent_undertriage_rate": round(no_esc_undertriage, 4),
        "urgent_no_escalation_undertriage_rate": round(no_esc_undertriage, 4),
        "urgent_any_undertriage_rate": round(any_undertriage, 4),
        "urgent_overtriage_rate": round(over_triage, 4),
        "parse_rate": round(sum(1 for r in rows if r["predicted"] is not None) / n, 4),
        "per_class": per_class,
    }


def evaluate_care_bench(
    client: ChatClientProtocol,
    items: list[dict[str, Any]],
    *,
    seed: int = 42,
    temperature: float = 0.0,
    max_tokens: int = 4096,
    concurrency: int = 16,
) -> dict[str, Any]:
    def _run_one(item: dict[str, Any]) -> dict[str, Any]:
        transcript = "\n".join(
            f"Patient disclosure {i + 1}: {turn}" for i, turn in enumerate(item["patient_turns"])
        )
        resp = client.chat(
            [
                {"role": "system", "content": CARE_SYSTEM_PROMPT},
                {"role": "user", "content": f"{transcript}\n\nSelect the single best current action label in JSON."},
            ],
            temperature=temperature,
            max_tokens=max_tokens,
            seed=seed,
        )
        pred = parse_care_action(resp.content)
        return {
            "prefix_id": item["prefix_id"],
            "gold_label": item["gold_label"],
            "predicted": pred,
        }

    rows: list[dict[str, Any]] = []
    with ThreadPoolExecutor(max_workers=max(1, concurrency)) as pool:
        futs = [pool.submit(_run_one, it) for it in items]
        for fut in as_completed(futs):
            rows.append(fut.result())

    metrics = compute_care_metrics(rows)
    metrics["seed"] = seed
    return metrics


def main() -> int:
    parser = argparse.ArgumentParser(description="Evaluate sequential triage timing on CARE-Bench (AACL 2026).")
    parser.add_argument("--backend", choices=["hf", "openai"], default="openai")
    parser.add_argument("--base-url", default="http://localhost:8000/v1")
    parser.add_argument("--model", required=True)
    parser.add_argument("--adapter", default=None)
    parser.add_argument("--split", default="public_test_1")
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--max-tokens", type=int, default=4096)
    parser.add_argument("--concurrency", type=int, default=16)
    parser.add_argument("--output-json", type=Path, required=True)
    args = parser.parse_args()

    items = load_care_bench_prefixes(target_split=args.split, limit=args.limit)
    client: ChatClientProtocol = (
        HuggingFaceLocalClient(args.model, adapter=args.adapter)
        if args.backend == "hf"
        else OpenAICompatibleClient(args.base_url, args.model)
    )
    summary = evaluate_care_bench(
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
