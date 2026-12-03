"""End-to-end clean dataset builder for OpenClinician SFT, Stage 2a RL, and OpenClinician-Eval-v2 (v2.1).

Hardened against all audited contamination, split-leakage, and Parquet traps:
- Strictly disjoint train / validation / eval splits; audits BOTH ``train`` AND ``val`` against
  all eval corpora AND audits ``train`` against ``val``.
- Audits chief complaint + initial message separately alongside full encounter text so long traces
  never dilute TF-IDF similarity.
- Shuffles DDXPlus rows with a fixed seed and enforces the ``<= 25%`` cap AFTER contamination filtering.
- Fails loud on missing ``--eval-corpus`` files (supports JSONL and CSV) and narrows ``except ImportError``
  around PyArrow Parquet export so schema errors never pass silently.
"""

from __future__ import annotations

import argparse
import csv
import json
import random
from collections import Counter
from pathlib import Path
from typing import Any

from projects.clinician_agent.data.contamination import audit_contamination, is_forbidden_train_source
from projects.clinician_agent.data.encounter_generator import (
    EVAL_ARCHETYPES,
    VAL_ARCHETYPES,
    build_calgary_cambridge_sft_trace,
    generate_encounters,
)
from projects.clinician_agent.env.clinician_env import (
    encounter_from_dict,
    encounter_to_dict,
    format_encounter_user_prompt,
)
from projects.clinician_agent.env.grader import silent_finish_audit
from projects.clinician_agent.env.schemas import PatientEncounter


def _encounter_full_text(enc: PatientEncounter) -> str:
    parts = [
        enc.chief_complaint,
        enc.initial_message,
        enc.ground_truth_diagnosis,
        *(h.response for h in enc.hidden_history),
        *(m.finding for m in enc.available_modalities),
    ]
    return " ".join(p for p in parts if p)


def _encounter_short_text(enc: PatientEncounter) -> str:
    return f"{enc.chief_complaint} {enc.initial_message}".strip()


def _load_extra_encounters(paths: list[Path]) -> list[PatientEncounter]:
    loaded: list[PatientEncounter] = []
    for path in paths:
        if not path.exists():
            raise FileNotFoundError(f"Extra encounter JSONL not found: {path}")
        with path.open("r", encoding="utf-8") as fh:
            for line_no, raw in enumerate(fh, start=1):
                line = raw.strip()
                if not line:
                    continue
                row = json.loads(line)
                enc_dict = row.get("encounter") if isinstance(row.get("encounter"), dict) else row
                enc = encounter_from_dict(enc_dict)
                if is_forbidden_train_source(enc.source_dataset):
                    raise ValueError(
                        f"Refusing forbidden training source {enc.source_dataset!r} at {path}:{line_no}"
                    )
                loaded.append(enc)
    return loaded


def _load_external_eval_texts(paths: list[Path]) -> tuple[list[str], list[str]]:
    texts: list[str] = []
    ids: list[str] = []
    for path in paths:
        if not path.exists():
            raise FileNotFoundError(f"External eval corpus file not found: {path}")
        if path.suffix.lower() == ".csv":
            with path.open("r", encoding="utf-8", newline="") as fh:
                for row in csv.DictReader(fh):
                    pieces = [
                        str(row.get(k, ""))
                        for k in ("stem", "question", "text", "prompt", "Case Information", "initial_message")
                        if row.get(k)
                    ]
                    if pieces:
                        texts.append(" ".join(pieces))
                        ids.append(str(row.get("pmid") or row.get("question_id") or row.get("id") or ""))
            continue

        with path.open("r", encoding="utf-8") as fh:
            for raw in fh:
                line = raw.strip()
                if not line:
                    continue
                try:
                    row = json.loads(line)
                except json.JSONDecodeError:
                    texts.append(line)
                    ids.append("")
                    continue
                if isinstance(row, dict):
                    pieces = [
                        str(row.get(k, ""))
                        for k in (
                            "text",
                            "prompt",
                            "question",
                            "stem",
                            "Case Information",
                            "Physical Examination",
                            "Diagnostic Tests",
                            "initial_message",
                        )
                        if row.get(k)
                    ]
                    if pieces:
                        texts.append(" ".join(pieces))
                        ids.append(str(row.get("pmid") or row.get("source_pmid") or row.get("id") or ""))
    return texts, ids


def _to_halo_rl_row(enc: PatientEncounter) -> dict[str, Any]:
    """Serialize an encounter to Halo 1.3.0 Env-GRPO schema (`prompt` + serialized `answer` JSON)."""
    return {
        "encounter_id": enc.encounter_id,
        "source_dataset": enc.source_dataset,
        "scenario_pack": enc.scenario_pack,
        "prompt": format_encounter_user_prompt(enc),
        "answer": json.dumps(encounter_to_dict(enc), ensure_ascii=False),
    }


def _write_jsonl(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as fh:
        for row in rows:
            fh.write(json.dumps(row, ensure_ascii=False) + "\n")


def _maybe_write_parquet(jsonl_path: Path, rows: list[dict[str, Any]]) -> bool:
    try:
        import pyarrow as pa  # type: ignore[import-not-found]
        import pyarrow.parquet as pq  # type: ignore[import-not-found]
    except ImportError:
        return False
    parquet_path = jsonl_path.with_suffix(".parquet")
    table = pa.Table.from_pylist(rows)
    pq.write_table(table, parquet_path)
    return True


def _audit_dual_granularity(
    candidate_encs: list[PatientEncounter],
    reference_texts: list[str],
    reference_ids: list[str],
) -> set[int]:
    """Audit BOTH full encounter text AND short intake text against reference eval texts."""
    sources = [e.source_dataset for e in candidate_encs]
    cids = [e.source_pmid for e in candidate_encs]
    hits_full = audit_contamination(
        [_encounter_full_text(e) for e in candidate_encs],
        reference_texts,
        train_sources=sources,
        train_ids=cids,
        eval_ids=reference_ids,
    )
    hits_short = audit_contamination(
        [_encounter_short_text(e) for e in candidate_encs],
        reference_texts,
        train_sources=sources,
        train_ids=cids,
        eval_ids=reference_ids,
    )
    return {h.train_index for h in (*hits_full, *hits_short)}


def build_all_datasets(
    output_dir: Path,
    *,
    train_procedural_count: int = 360,
    val_count: int | None = None,
    eval_count: int | None = None,
    extra_train_paths: list[Path] | None = None,
    external_eval_paths: list[Path] | None = None,
    max_ddxplus_fraction: float = 0.25,
    shuffle_seed: int = 2026,
) -> dict[str, Any]:
    """Build, decontaminate, silent-finish-audit, and export SFT, RL, and Eval splits."""
    val_n = len(VAL_ARCHETYPES) if val_count is None else val_count
    eval_n = len(EVAL_ARCHETYPES) if eval_count is None else eval_count

    train_encs = generate_encounters(split="train", count=train_procedural_count, seed=42)
    val_encs = generate_encounters(split="val", count=val_n, seed=500_001, allow_resample=(val_n > len(VAL_ARCHETYPES)))
    eval_encs = generate_encounters(split="eval", count=eval_n, seed=900_001, allow_resample=(eval_n > len(EVAL_ARCHETYPES)))

    if extra_train_paths:
        train_encs = train_encs + _load_extra_encounters(extra_train_paths)

    # Full eval reference corpus (OpenClinician-Eval-v2 + external 2026 benchmarks).
    eval_texts = [_encounter_full_text(e) for e in eval_encs] + [_encounter_short_text(e) for e in eval_encs]
    eval_ids = [e.source_pmid for e in eval_encs] + [e.source_pmid for e in eval_encs]
    if external_eval_paths:
        ext_texts, ext_ids = _load_external_eval_texts(external_eval_paths)
        eval_texts.extend(ext_texts)
        eval_ids.extend(ext_ids)

    # 1. Audit val split against eval corpus (must be clean).
    val_flagged = _audit_dual_granularity(val_encs, eval_texts, eval_ids)
    if val_flagged:
        raise RuntimeError(f"Validation split had {len(val_flagged)} contamination hits against eval corpus.")

    # 2. Audit train split against BOTH eval corpus AND val split!
    val_ref_texts = [_encounter_full_text(e) for e in val_encs] + [_encounter_short_text(e) for e in val_encs]
    val_ref_ids = [e.source_pmid for e in val_encs] + [e.source_pmid for e in val_encs]
    flagged_train = _audit_dual_granularity(train_encs, eval_texts + val_ref_texts, eval_ids + val_ref_ids)
    clean_train = [e for idx, e in enumerate(train_encs) if idx not in flagged_train]

    # 3. Enforce shuffled DDXPlus <= 25% cap AFTER contamination filtering.
    ddx_clean = [e for e in clean_train if "ddxplus" in e.source_dataset.lower()]
    non_ddx_clean = [e for e in clean_train if "ddxplus" not in e.source_dataset.lower()]
    rng = random.Random(shuffle_seed)
    rng.shuffle(ddx_clean)
    max_ddx_allowed = int((max_ddxplus_fraction / max(1e-6, 1.0 - max_ddxplus_fraction)) * len(non_ddx_clean))
    clean_train = non_ddx_clean + ddx_clean[:max_ddx_allowed]
    rng.shuffle(clean_train)

    # 4. Re-verify ZERO residual hits on final train split.
    residual = _audit_dual_granularity(clean_train, eval_texts + val_ref_texts, eval_ids + val_ref_ids)
    if residual:
        raise RuntimeError(f"Residual contamination hits remain after filtering: {len(residual)}")

    # 5. Mandatory silent-finish ceiling audits (0-tool + 1-useless-question, DAPO + MaxRL).
    sf_train = silent_finish_audit(clean_train, non_negative_reward_mode=False)
    sf_train_maxrl = silent_finish_audit(clean_train, non_negative_reward_mode=True)
    sf_val = silent_finish_audit(val_encs, non_negative_reward_mode=False)
    sf_eval = silent_finish_audit(eval_encs, non_negative_reward_mode=False)
    if not (sf_train["passed"] and sf_train_maxrl["passed"] and sf_val["passed"] and sf_eval["passed"]):
        raise RuntimeError(
            f"Silent-finish audit failed: train={sf_train}, maxrl={sf_train_maxrl}, val={sf_val}, eval={sf_eval}"
        )

    # 6. Build verified thought-aligned Calgary-Cambridge SFT traces + Halo RL rows.
    sft_train_rows = [build_calgary_cambridge_sft_trace(e) for e in clean_train]
    sft_val_rows = [build_calgary_cambridge_sft_trace(e) for e in val_encs]
    rl_train_rows = [_to_halo_rl_row(e) for e in clean_train]
    rl_val_rows = [_to_halo_rl_row(e) for e in val_encs]
    eval_rows = [_to_halo_rl_row(e) for e in eval_encs]

    output_dir.mkdir(parents=True, exist_ok=True)
    files = {
        "sft_train": (output_dir / "sft_train.jsonl", sft_train_rows),
        "sft_val": (output_dir / "sft_val.jsonl", sft_val_rows),
        "rl_stage2a_train": (output_dir / "rl_stage2a_train.jsonl", rl_train_rows),
        "rl_stage2a_val": (output_dir / "rl_stage2a_val.jsonl", rl_val_rows),
        "openclinician_eval_v2": (output_dir / "openclinician_eval_v2.jsonl", eval_rows),
    }
    parquet_written: dict[str, bool] = {}
    for key, (path, rows) in files.items():
        _write_jsonl(path, rows)
        parquet_written[key] = _maybe_write_parquet(path, rows)

    report = {
        "counts": {
            "train_input": len(train_encs),
            "train_dropped_contamination": len(flagged_train),
            "train_clean": len(clean_train),
            "val": len(val_encs),
            "eval_v2": len(eval_encs),
        },
        "train_pack_distribution": dict(Counter(e.scenario_pack for e in clean_train)),
        "val_pack_distribution": dict(Counter(e.scenario_pack for e in val_encs)),
        "eval_pack_distribution": dict(Counter(e.scenario_pack for e in eval_encs)),
        "train_source_distribution": dict(Counter(e.source_dataset for e in clean_train)),
        "contamination_audit": {
            "initial_train_hits": len(flagged_train),
            "val_hits": len(val_flagged),
            "residual_hits": len(residual),
            "eval_corpus_size": len(eval_texts),
        },
        "silent_finish_audit": {
            "train_dapo": sf_train,
            "train_maxrl": sf_train_maxrl,
            "val": sf_val,
            "eval_v2": sf_eval,
        },
        "parquet_exported": parquet_written,
    }
    (output_dir / "dataset_audit_report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    return report


def main() -> int:
    parser = argparse.ArgumentParser(description="Build clean OpenClinician SFT, RL Stage 2a, and Eval v2 datasets.")
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--train-count", type=int, default=360)
    parser.add_argument("--val-count", type=int, default=None)
    parser.add_argument("--eval-count", type=int, default=None)
    parser.add_argument("--extra-train", type=Path, action="append", default=[])
    parser.add_argument("--eval-corpus", type=Path, action="append", default=[])
    parser.add_argument("--max-ddxplus-fraction", type=float, default=0.25)
    args = parser.parse_args()

    report = build_all_datasets(
        args.output_dir,
        train_procedural_count=args.train_count,
        val_count=args.val_count,
        eval_count=args.eval_count,
        extra_train_paths=args.extra_train,
        external_eval_paths=args.eval_corpus,
        max_ddxplus_fraction=args.max_ddxplus_fraction,
    )
    print(json.dumps(report, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
