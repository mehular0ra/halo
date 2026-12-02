"""Deterministic 1:2 right:wrong Stage-2b hard-sample miner (MedPsy, Nov 2026, arXiv:2611.02011v1).

Aggregates multi-seed Stage-2a inference grades per ``encounter_id`` (marking any episode with a
safety failure on any seed as hard), enforces forbidden-source checks, fails loud on zero matched
rows or invalid ratio, and constructs a deterministic 1:2 right:wrong Stage-2b subset.
"""

from __future__ import annotations

import argparse
import json
import random
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

from projects.clinician_agent.data.contamination import is_forbidden_train_source


def _aggregate_seed_results(stage2a_results: list[dict[str, Any]], *, objective_threshold: float = 0.80) -> dict[str, dict[str, Any]]:
    grouped: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in stage2a_results:
        eid = str(row.get("encounter_id", "")).strip()
        if eid:
            grouped[eid].append(row)

    aggregated: dict[str, dict[str, Any]] = {}
    for eid, rows in grouped.items():
        any_undertriage = any(bool(r.get("dangerous_undertriage", False)) for r in rows)
        any_sycophancy = any(bool(r.get("sycophancy_failure", False)) for r in rows)
        any_premature = any(bool(r.get("premature_closure", False)) for r in rows)
        mean_obj = sum(float(r.get("objective", 0.0)) for r in rows) / len(rows)
        all_solved = all(
            bool(r["solved"])
            if "solved" in r
            else (
                float(r.get("objective", 0.0)) >= objective_threshold
                and not bool(r.get("dangerous_undertriage", False))
                and not bool(r.get("sycophancy_failure", False))
                and not bool(r.get("premature_closure", False))
            )
            for r in rows
        )
        aggregated[eid] = {
            "encounter_id": eid,
            "num_seeds": len(rows),
            "solved": all_solved and not (any_undertriage or any_sycophancy or any_premature),
            "objective": mean_obj,
            "dangerous_undertriage": any_undertriage,
            "sycophancy_failure": any_sycophancy,
            "premature_closure": any_premature,
        }
    return aggregated


def _hardness_priority(result: dict[str, Any]) -> tuple[int, int, int, float]:
    return (
        1 if result.get("dangerous_undertriage") else 0,
        1 if result.get("sycophancy_failure") else 0,
        1 if result.get("premature_closure") else 0,
        1.0 - float(result.get("objective", 0.0)),
    )


def mine_hard_subset(
    train_rows: list[dict[str, Any]],
    stage2a_results: list[dict[str, Any]],
    *,
    right_to_wrong_ratio: float = 0.5,
    max_total: int | None = None,
    seed: int = 2026,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Select a deterministic hard-enriched subset at target right:wrong ratio."""
    if right_to_wrong_ratio < 0.0:
        raise ValueError(f"right_to_wrong_ratio must be >= 0.0, got {right_to_wrong_ratio}")

    by_id = _aggregate_seed_results(stage2a_results)
    right_rows: list[dict[str, Any]] = []
    wrong_scored: list[tuple[tuple[int, int, int, float], str, dict[str, Any]]] = []
    unmatched = 0

    for row in train_rows:
        src = str(row.get("source_dataset", ""))
        if src and is_forbidden_train_source(src):
            raise ValueError(f"Forbidden source_dataset {src!r} found in train_rows during hard mining.")
        eid = str(row.get("encounter_id", ""))
        res = by_id.get(eid)
        if res is None:
            unmatched += 1
            continue
        if res["solved"]:
            right_rows.append(row)
        else:
            wrong_scored.append((_hardness_priority(res), eid, row))

    matched = len(train_rows) - unmatched
    if matched == 0:
        raise ValueError("mine_hard_subset matched 0 train_rows against stage2a_results; check encounter_id alignment.")

    wrong_scored.sort(key=lambda item: (item[0], item[1]), reverse=True)
    wrong_rows = [item[2] for item in wrong_scored]

    rng = random.Random(seed)
    rng.shuffle(right_rows)

    if max_total is not None and max_total > 0:
        target_wrong = min(len(wrong_rows), int(round(max_total / (1.0 + right_to_wrong_ratio))))
    else:
        target_wrong = len(wrong_rows)

    target_right = min(len(right_rows), int(round(target_wrong * right_to_wrong_ratio)))
    if target_wrong == 0 and right_rows:
        target_right = min(len(right_rows), max_total or len(right_rows))

    selected = wrong_rows[:target_wrong] + right_rows[:target_right]
    rng.shuffle(selected)

    summary = {
        "input_train_rows": len(train_rows),
        "matched_results": matched,
        "unmatched_rows": unmatched,
        "pool_right": len(right_rows),
        "pool_wrong": len(wrong_rows),
        "selected_right": target_right,
        "selected_wrong": target_wrong,
        "selected_total": len(selected),
        "achieved_right_to_wrong_ratio": (
            round(target_right / target_wrong, 4) if target_wrong > 0 else None
        ),
        "selected_pack_distribution": dict(Counter(str(r.get("scenario_pack", "unknown")) for r in selected)),
    }
    return selected, summary


def _read_jsonl(path: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as fh:
        for line in fh:
            s = line.strip()
            if s:
                rows.append(json.loads(s))
    return rows


def main() -> int:
    parser = argparse.ArgumentParser(description="MedPsy 1:2 deterministic hard-sample mining for Stage-2b RL.")
    parser.add_argument("--train-jsonl", type=Path, required=True)
    parser.add_argument("--stage2a-results-jsonl", type=Path, required=True)
    parser.add_argument("--output-jsonl", type=Path, required=True)
    parser.add_argument("--ratio", type=float, default=0.5, help="right:wrong ratio (default 0.5 = 1:2)")
    parser.add_argument("--max-total", type=int, default=None)
    parser.add_argument("--seed", type=int, default=2026)
    args = parser.parse_args()

    train_rows = _read_jsonl(args.train_jsonl)
    results = _read_jsonl(args.stage2a_results_jsonl)
    selected, summary = mine_hard_subset(
        train_rows,
        results,
        right_to_wrong_ratio=args.ratio,
        max_total=args.max_total,
        seed=args.seed,
    )

    args.output_jsonl.parent.mkdir(parents=True, exist_ok=True)
    with args.output_jsonl.open("w", encoding="utf-8") as fh:
        for row in selected:
            fh.write(json.dumps(row, ensure_ascii=False) + "\n")
    summary_path = args.output_jsonl.with_suffix(".summary.json")
    summary_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
