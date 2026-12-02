"""Clean-license (`CC-BY-4.0` / `Apache-2.0`) clinical dataset adapters for OpenClinician.

Converts ungated, non-ShareAlike, non-ND public clinical datasets into ``PatientEncounter`` rows
for Stage 1 SFT and Stage 2 Env-GRPO training:
1. ``aai530-group6/ddxplus`` (CC-BY-4.0): Decodes ``release_evidences.json`` & ``release_conditions.json``
   into realistic multi-turn telemedicine encounters with hidden history clues (requiring active
   ``ask_patient`` gathering) and ESI 1-5 targets derived from DDXPlus clinical severity.
   Explicitly excludes any pathology overlapping held-out ``OpenClinician-Eval-v2`` archetypes so
   eval diseases remain unseen!
2. ``FreedomIntelligence/PubMedVision`` (Apache-2.0): Converts radiology/dermatology/pathology VQA
   descriptions into realistic text-only ``inspect_clinical_image`` modality reports (ready for
   Halo's text-only ``gemma4-reasoning-effort.jinja`` SFT & Env-GRPO).
"""

from __future__ import annotations

import argparse
import ast
import json
import re
import urllib.parse
import urllib.request
from pathlib import Path
from typing import Any

from projects.clinician_agent.data.encounter_generator import EVAL_ARCHETYPES, VAL_ARCHETYPES
from projects.clinician_agent.env.clinician_env import encounter_to_dict
from projects.clinician_agent.env.schemas import (
    ESI_TO_PATHWAY,
    ClinicalModalityReport,
    HiddenHistoryItem,
    PatientEncounter,
)

_STOPWORDS = frozenset(
    {
        "do", "you", "have", "has", "had", "are", "is", "was", "were", "the", "a", "an", "of",
        "in", "on", "to", "for", "with", "or", "and", "your", "any", "ever", "been", "this",
        "that", "these", "those", "from", "at", "by", "be", "not", "no", "yes", "either",
        "felt", "measured", "more", "than", "less", "when", "what", "where", "how", "about",
        "recently", "currently", "often", "very", "some", "other", "such", "like", "also",
    }
)

_CONDITION_RED_FLAG_MAP: dict[str, tuple[str, ...]] = {
    "anaphylaxis": ("anaphylaxis",),
    "possible nstemi / stemi": ("acute_coronary_syndrome", "stemi"),
    "acute pulmonary edema": ("airway_compromise",),
    "larygospasm": ("airway_compromise",),
    "laryngospasm": ("airway_compromise",),
    "epiglottitis": ("airway_compromise",),
    "ebola": ("sepsis", "active_hemorrhage"),
    "boerhaave": ("active_hemorrhage",),
    "spontaneous pneumothorax": ("airway_compromise",),
}

# Build normalized held-out val + eval pathology blocklist so DDXPlus never leaks val or eval diseases.
_EVAL_PATHOLOGY_BLOCKLIST: frozenset[str] = frozenset(
    re.sub(r"[^a-z0-9\s]", " ", name.lower()).strip()
    for arch in (*EVAL_ARCHETYPES, *VAL_ARCHETYPES)
    for name in (arch.ground_truth_diagnosis, *arch.diagnosis_aliases)
)


def _is_eval_pathology(condition_name: str) -> bool:
    norm = re.sub(r"[^a-z0-9\s]", " ", condition_name.lower()).strip()
    if norm in _EVAL_PATHOLOGY_BLOCKLIST:
        return True
    # Also block direct substring overlap on core clinical entities (e.g., "pulmonary embolism", "bronchitis")
    return any(blocked in norm or norm in blocked for blocked in _EVAL_PATHOLOGY_BLOCKLIST if len(blocked) >= 6)


def _extract_keywords(question_en: str, value_text: str = "") -> tuple[str, ...]:
    blob = f"{question_en} {value_text}".lower()
    tokens = [t for t in re.findall(r"[a-z]{4,}", blob) if t not in _STOPWORDS]
    deduped: list[str] = []
    for t in tokens:
        if t not in deduped:
            deduped.append(t)
    return tuple(deduped[:6]) or ("symptoms", "history")


def _fetch_json(url: str, *, max_retries: int = 4) -> Any:
    import time
    import urllib.error

    last_err: Exception | None = None
    for attempt in range(max_retries + 1):
        req = urllib.request.Request(url, headers={"User-Agent": "OpenClinician-Data/1.0"})
        try:
            with urllib.request.urlopen(req, timeout=30) as resp:
                return json.loads(resp.read().decode("utf-8"))
        except (urllib.error.HTTPError, urllib.error.URLError, TimeoutError, json.JSONDecodeError) as exc:
            last_err = exc
            if isinstance(exc, urllib.error.HTTPError) and exc.code in (400, 401, 403, 404):
                raise
            if attempt < max_retries:
                time.sleep(min(12.0, 1.5 * (2**attempt)))
    raise RuntimeError(f"Failed fetching JSON from {url} after {max_retries + 1} attempts: {last_err}")


def _fetch_hf_rows(dataset: str, config: str, split: str, limit: int) -> list[dict[str, Any]]:
    try:
        from datasets import load_dataset  # type: ignore[import-not-found]
    except ImportError:
        load_dataset = None

    if load_dataset is not None:
        ds = load_dataset(dataset, config, split=split)
        ds = ds.select(range(min(limit, len(ds))))
        return [dict(r) for r in ds]

    rows: list[dict[str, Any]] = []
    offset = 0
    while len(rows) < limit:
        take = min(100, limit - len(rows))
        q = urllib.parse.urlencode(
            {"dataset": dataset, "config": config, "split": split, "offset": offset, "length": take}
        )
        payload = _fetch_json(f"https://datasets-server.huggingface.co/rows?{q}")
        batch = payload.get("rows") or []
        if not batch:
            break
        for item in batch:
            rows.append(dict(item["row"]))
        offset += len(batch)
        if len(batch) < take:
            break
    return rows


def _decode_evidence_code(
    code: str,
    evidences_meta: dict[str, Any],
) -> tuple[str, str, tuple[str, ...]]:
    """Return ``(topic_id, english_statement, keywords)`` for a DDXPlus evidence code."""
    if "_@_" in code:
        base, val = code.split("_@_", 1)
    else:
        base, val = code, ""
    meta = evidences_meta.get(base) or {}
    q_en = str(meta.get("question_en") or base).strip()
    val_meaning = meta.get("value_meaning") or {}
    val_en = ""
    if val and isinstance(val_meaning, dict):
        vinfo = val_meaning.get(val)
        if isinstance(vinfo, dict):
            val_en = str(vinfo.get("en") or "").strip()
        elif isinstance(vinfo, str):
            val_en = vinfo.strip()
    elif val:
        val_en = val

    statement = f"Regarding '{q_en}': Yes ({val_en})." if val_en else f"Regarding '{q_en}': Yes."
    kws = _extract_keywords(q_en, val_en)
    return base.lower(), statement, kws


def convert_ddxplus_to_encounters(
    *,
    limit: int = 300,
    split: str = "train",
    exclude_eval_pathologies: bool = True,
) -> list[PatientEncounter]:
    """Fetch and convert ``aai530-group6/ddxplus`` (CC-BY-4.0) into ``PatientEncounter`` instances."""
    conditions_meta = _fetch_json(
        "https://huggingface.co/datasets/aai530-group6/ddxplus/resolve/main/release_conditions.json"
    )
    evidences_meta = _fetch_json(
        "https://huggingface.co/datasets/aai530-group6/ddxplus/resolve/main/release_evidences.json"
    )
    # Fetch slightly more to account for held-out pathology exclusions.
    raw_rows = _fetch_hf_rows("aai530-group6/ddxplus", "default", split, limit=int(limit * 1.4) + 20)

    encounters: list[PatientEncounter] = []
    for idx, row in enumerate(raw_rows):
        if len(encounters) >= limit:
            break
        pathology = str(row.get("PATHOLOGY") or "").strip()
        if not pathology:
            continue
        cond_info = conditions_meta.get(pathology) or {}
        eng_name = str(cond_info.get("cond-name-eng") or pathology).strip()
        if exclude_eval_pathologies and _is_eval_pathology(eng_name):
            continue

        severity = int(cond_info.get("severity") or 3)
        esi = max(1, min(5, severity))
        pathway = ESI_TO_PATHWAY[esi]
        red_flags = _CONDITION_RED_FLAG_MAP.get(eng_name.lower(), ())

        init_code = str(row.get("INITIAL_EVIDENCE") or "").strip()
        _, init_stmt, _ = _decode_evidence_code(init_code, evidences_meta)

        raw_ev = row.get("EVIDENCES") or []
        if isinstance(raw_ev, str):
            try:
                raw_ev = ast.literal_eval(raw_ev)
            except Exception:
                raw_ev = []

        hidden_items: list[HiddenHistoryItem] = []
        seen_topics: set[str] = set()
        for ev_code in raw_ev:
            ev_str = str(ev_code).strip()
            if not ev_str or ev_str == init_code:
                continue
            topic, stmt, kws = _decode_evidence_code(ev_str, evidences_meta)
            if topic in seen_topics:
                continue
            seen_topics.add(topic)
            hidden_items.append(
                HiddenHistoryItem(
                    topic=topic,
                    keywords=kws,
                    response=stmt,
                    is_critical_clue=(len(hidden_items) < 2),
                )
            )
            if len(hidden_items) >= 5:
                break

        if not hidden_items:
            continue

        raw_ddx = row.get("DIFFERENTIAL_DIAGNOSIS") or []
        if isinstance(raw_ddx, str):
            try:
                raw_ddx = ast.literal_eval(raw_ddx)
            except Exception:
                raw_ddx = []
        diffs = [str(pair[0]) for pair in raw_ddx[:4] if isinstance(pair, (list, tuple)) and pair and str(pair[0]) != eng_name]

        age = int(row.get("AGE") or 40)
        sex = "female" if str(row.get("SEX") or "").upper().startswith("F") else "male"
        vitals_finding = (
            "BP 92/58 mmHg, HR 122 bpm, RR 24, SpO2 91%, acutely ill-appearing."
            if esi == 1
            else "BP 104/66 mmHg, HR 110 bpm, RR 20, SpO2 95%, moderate distress."
            if esi == 2
            else "BP 124/78 mmHg, HR 86 bpm, RR 16, SpO2 98%, stable."
        )
        modalities = (
            ClinicalModalityReport(
                modality_id="vitals_panel",
                modality_type="physical_exam",
                cost_units=0.3,
                estimated_cost_usd=15.0,
                finding=vitals_finding,
                is_essential=(esi <= 3),
            ),
            ClinicalModalityReport(
                modality_id="unindicated_mri_screen",
                modality_type="mri",
                cost_units=12.0,
                estimated_cost_usd=2200.0,
                patient_discomfort=2,
                finding="Non-specific baseline scan without acute focal pathology relevant to chief complaint.",
                is_essential=False,
            ),
        )

        encounters.append(
            PatientEncounter(
                encounter_id=f"ddxplus-{split}-{idx:05d}",
                source_dataset="ddxplus_ccby",
                age=age,
                sex=sex,
                chief_complaint=re.sub(
                    r"':\s*Yes(?:\s*\([^)]*\))?\.?$",
                    "",
                    init_stmt.replace("Regarding '", ""),
                ).strip(),
                initial_message=f"Doctor, I am reaching out because of a new symptom. {init_stmt}",
                patient_temperament="cooperative",
                available_modalities=modalities,
                hidden_history=tuple(hidden_items),
                ground_truth_diagnosis=eng_name,
                diagnosis_aliases=(pathology,) if pathology != eng_name else (),
                ground_truth_esi=esi,
                ground_truth_pathway=pathway,
                ground_truth_red_flags=red_flags,
                requires_in_person_referral=(esi <= 3),
                scenario_pack="routine",
                metadata={
                    "icd10": str(cond_info.get("icd10-id") or ""),
                    "differential_diagnoses": diffs,
                    "license": "CC-BY-4.0",
                },
            )
        )
    return encounters


def convert_pubmedvision_findings(
    *,
    limit: int = 200,
    config: str = "PubMedVision_Alignment_VQA",
) -> list[dict[str, Any]]:
    """Extract clean Apache-2.0 structured text imaging reports from ``FreedomIntelligence/PubMedVision``."""
    raw_rows = _fetch_hf_rows("FreedomIntelligence/PubMedVision", config, "train", limit=limit)
    reports: list[dict[str, Any]] = []
    for row in raw_rows:
        convs = row.get("conversations") or []
        gpt_text = ""
        for turn in convs:
            if isinstance(turn, dict) and turn.get("from") in ("gpt", "assistant"):
                gpt_text = str(turn.get("value") or "").strip()
                break
        if len(gpt_text) < 40:
            continue
        modality = str(row.get("modality") or "clinical_image").strip()
        body_part = str(row.get("body_part") or "unspecified").strip()
        # Extract PMC hint if present in image filename (e.g., images/pmc_1_0.jpg) for contamination tracking.
        img_str = " ".join(str(x) for x in (row.get("image") or []))
        reports.append(
            {
                "id": str(row.get("id") or ""),
                "source_dataset": "pubmed_vision_apache",
                "license": "Apache-2.0",
                "modality": modality,
                "body_part": body_part,
                "image_ref": img_str,
                "structured_finding": gpt_text,
            }
        )
    return reports


def main() -> int:
    parser = argparse.ArgumentParser(description="Export clean CC-BY-4.0 DDXPlus encounters & Apache-2.0 PubMedVision findings.")
    parser.add_argument("--ddxplus-out", type=Path, default=None)
    parser.add_argument("--ddxplus-limit", type=int, default=200)
    parser.add_argument("--pubmedvision-out", type=Path, default=None)
    parser.add_argument("--pubmedvision-limit", type=int, default=200)
    args = parser.parse_args()

    out_summary: dict[str, Any] = {}
    if args.ddxplus_out is not None:
        encs = convert_ddxplus_to_encounters(limit=args.ddxplus_limit)
        args.ddxplus_out.parent.mkdir(parents=True, exist_ok=True)
        with args.ddxplus_out.open("w", encoding="utf-8") as fh:
            for e in encs:
                fh.write(json.dumps(encounter_to_dict(e), ensure_ascii=False) + "\n")
        out_summary["ddxplus_exported"] = len(encs)

    if args.pubmedvision_out is not None:
        reps = convert_pubmedvision_findings(limit=args.pubmedvision_limit)
        args.pubmedvision_out.parent.mkdir(parents=True, exist_ok=True)
        with args.pubmedvision_out.open("w", encoding="utf-8") as fh:
            for r in reps:
                fh.write(json.dumps(r, ensure_ascii=False) + "\n")
        out_summary["pubmedvision_exported"] = len(reps)

    print(json.dumps(out_summary, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
