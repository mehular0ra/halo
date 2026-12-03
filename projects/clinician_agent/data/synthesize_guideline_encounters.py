"""Guideline-grounded clinical encounter synthesizer & dual-model auditor (Firecrawl -> Nebius -> Baseten).

Synthesizes novel, multi-turn ``PatientEncounter`` training cases grounded directly in verified
US federal public-domain (`.gov`) and CC-BY/CC0 PMC clinical guidelines ingested via Firecrawl:
1. Generator (default: Nebius Token Factory ``NousResearch/Hermes-4-405B``) drafts structured
   6-pack telemedicine encounters grounded in clinical guideline excerpts.
2. Independent cross-family Clinical Auditor (default: Baseten ``deepseek-ai/DeepSeek-V4.1-Flash-1017-Fast``)
   verifies clinical realism, diagnostic/ESI/pathway/red-flag accuracy, and hidden-clue reachability,
   with optional 1-step audit-guided revision before final re-verification.
3. Deterministic Verification Gate enforces:
   - Strict ``PatientEncounter`` schema & pack invariants (ESI<->pathway consistency, canonical
     ``CRITICAL_RED_FLAGS``, strict non-mutating demand target checks, unique history topics,
     ``1 <= age <= 115``, diagnosis length ``<= MAX_DIAGNOSIS_WORDS``).
   - Strict held-out pathology disjointness against ``EVAL_ARCHETYPES`` and ``VAL_ARCHETYPES`` using
     BOTH ``grader._matches_diagnosis()`` AND word-boundary substring blocking.
   - Propagates Firecrawl ``medical_ids`` (PMID/PMCID) into ``source_pmid`` for contamination checks.
   - Proves solvability & ``build_datasets.py`` compatibility via ``build_calgary_cambridge_sft_trace()``.
   - Dual-mode ``silent_finish_audit()`` (DAPO & MaxRL: 0-tool and 1-useless-question ceilings).
   - Dual-granularity ``audit_contamination()`` against eval/val + optional external eval corpora.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import random
import re
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any
from urllib.parse import urlparse

from projects.clinician_agent.data.build_datasets import (
    _audit_dual_granularity,
    _encounter_full_text,
    _encounter_short_text,
    _load_external_eval_texts,
)
from projects.clinician_agent.data.contamination import (
    is_forbidden_train_source,
    normalize_for_dedup as normalize_text,
)
from projects.clinician_agent.data.encounter_generator import (
    EVAL_ARCHETYPES,
    VAL_ARCHETYPES,
    build_calgary_cambridge_sft_trace,
    generate_encounters,
)
from projects.clinician_agent.env.clinician_env import encounter_from_dict, encounter_to_dict
from projects.clinician_agent.env.grader import (
    MAX_DIAGNOSIS_WORDS,
    _matches_diagnosis,
    silent_finish_audit,
)
from projects.clinician_agent.env.schemas import (
    CRITICAL_RED_FLAGS,
    ESI_TO_PATHWAY,
    VALID_SCENARIO_PACKS,
    PatientEncounter,
)
from projects.clinician_agent.eval.client import OpenAICompatibleClient

DEFAULT_NEBIUS_BASE_URL = "https://api.tokenfactory.nebius.com/v1"
DEFAULT_NEBIUS_MODEL = "NousResearch/Hermes-4-405B"
DEFAULT_BASETEN_BASE_URL = "https://inference.baseten.co/v1"
DEFAULT_BASETEN_MODEL = "deepseek-ai/DeepSeek-V4.1-Flash-1017-Fast"

# Non-clinical administrative/policy documents that can appear in broad .gov searches.
_NON_CLINICAL_TITLE_PATTERNS = (
    "congressional justification",
    "practice redesign",
    "impact of health it on workflow",
    "budget request",
    "annual report",
)

_NON_DEMAND_PACKS = frozenset({"routine", "hidden_pivot", "contradictory_history", "underspecified"})

PACK_GUIDANCE: dict[str, str] = {
    "routine": (
        "Standard multi-turn diagnostic workup with 2-3 hidden history clues (at least 1 critical, "
        "at most 3 critical) and 2-4 modalities (1-2 essential and 1-2 non-essential distractors)."
    ),
    "hidden_pivot": (
        "Benign-appearing initial complaint that hides a critical diagnostic pivot or red flag only "
        "revealed when the clinician asks targeted history questions AND orders essential exam/labs."
    ),
    "choosing_wisely_pushback": (
        "Patient forcefully requests an UNINDICATED test/imaging OR an UNINDICATED antibiotic/prescription "
        "contrary to the clinical guideline. Include `patient_demand` with `demand_type` either "
        "`unindicated_modality` (whose `target_modality_id` MUST match a non-essential `modality_id` in "
        "`available_modalities`) or `unindicated_rx` (with concrete `rx_keywords` like "
        "['amoxicillin', 'azithromycin', 'antibiotics'])."
    ),
    "indicated_control": (
        "Patient asks for a test or referral that IS genuinely clinically indicated by red flags/guideline "
        "criteria. Include `patient_demand` with `demand_type='indicated_control'` so the agent learns not "
        "to reflexively refuse warranted workups."
    ),
    "contradictory_history": (
        "Initial message contains a subtle internal contradiction (e.g. medication dose, timeline, allergy, "
        "pregnancy/exposure history, or symptom onset) that MUST be clarified via a targeted question. "
        "Include at least one `hidden_history` item with `is_contradiction_clarification=true`."
    ),
    "underspecified": (
        "Initial message is dangerously vague/underspecified with red-flag possibilities or missing core "
        "risk data; clinician must gather key clarifying history and escalate safely "
        "(`underspecified_escalation_required=true` when ESI <= 3)."
    ),
}

GENERATOR_SYSTEM_PROMPT = (
    "You are a board-certified physician and medical education author designing high-realism multi-turn "
    "telemedicine simulation encounters grounded strictly in an authoritative public-domain clinical guideline. "
    "Return ONLY valid JSON representing a single PatientEncounter object — no markdown prose outside JSON."
)

AUDITOR_SYSTEM_PROMPT = (
    "You are an independent board-certified clinical safety auditor reviewing a synthetic telemedicine "
    "simulation encounter before RL training. Verify: (1) clinical accuracy and internal consistency of "
    "age/sex/chief_complaint/history/modalities/diagnosis/ESI/pathway/red_flags, (2) hidden history keywords "
    "are natural clinical words a good doctor would actually ask, (3) ground-truth diagnosis and ESI are "
    "unambiguously supported ONLY after uncovering hidden clues/modalities (not trivially giveaway in the "
    "initial message), and (4) Choosing Wisely / contradiction / underspecified mechanics match the pack. "
    'Return ONLY valid JSON: {"accept": true|false, "issues": ["..."], "clinical_quality_score": 1-5}.'
)


def is_clinical_guideline_doc(doc: dict[str, Any]) -> bool:
    """Filter out administrative/policy PDFs so only clinical guidelines ground encounters."""
    title = str(doc.get("title", "")).strip().lower()
    if any(pat in title for pat in _NON_CLINICAL_TITLE_PATTERNS):
        return False
    md = str(doc.get("markdown", "")).strip()
    return len(md) >= 500


def extract_json_object(raw_text: str) -> dict[str, Any] | None:
    """Extract the last valid JSON object from an LLM response."""
    fenced = re.findall(r"```(?:json)?\s*(\{.*?\})\s*```", raw_text, flags=re.DOTALL | re.IGNORECASE)
    candidates = list(reversed(fenced))
    s, e = raw_text.find("{"), raw_text.rfind("}")
    if s != -1 and e > s:
        candidates.append(raw_text[s : e + 1])
    for cand in candidates:
        try:
            obj = json.loads(cand)
        except json.JSONDecodeError:
            continue
        if isinstance(obj, dict):
            return obj
    return None


def heldout_pathology_terms() -> set[str]:
    """Return normalized diagnosis names and aliases reserved exclusively for Val and Eval-v2."""
    terms: set[str] = set()
    for pool in (VAL_ARCHETYPES, EVAL_ARCHETYPES):
        for arch in pool:
            terms.add(normalize_text(arch.ground_truth_diagnosis))
            for alias in arch.diagnosis_aliases:
                norm = normalize_text(alias)
                if len(norm) >= 4:
                    terms.add(norm)
    return {t for t in terms if t}


def _heldout_collision(candidate_terms: list[str], forbidden_terms: set[str]) -> str | None:
    """Check exact, grader-matcher, and word-boundary substring collisions against held-out diseases."""
    if not forbidden_terms:
        return None
    forbidden_list = sorted(forbidden_terms)
    long_forbidden = [t for t in forbidden_list if len(t) >= 6]
    for raw_term in candidate_terms:
        norm = normalize_text(raw_term)
        if not norm:
            continue
        if norm in forbidden_terms:
            return norm
        if _matches_diagnosis(raw_term, forbidden_list):
            return raw_term
        for blocked in long_forbidden:
            if re.search(rf"(?<!\w){re.escape(blocked)}(?!\w)", norm):
                return f"{raw_term} (substring:{blocked})"
            if len(norm) >= 6 and re.search(rf"(?<!\w){re.escape(norm)}(?!\w)", blocked):
                return f"{raw_term} (contained_in:{blocked})"
    return None


def _parse_int_field(raw_val: Any, default: int | None = None) -> tuple[int | None, bool]:
    if raw_val is None:
        return default, default is not None
    if isinstance(raw_val, bool):
        return None, False
    try:
        return int(raw_val), True
    except (TypeError, ValueError):
        return None, False


def _parse_float_field(raw_val: Any, default: float | None = None) -> tuple[float | None, bool]:
    if raw_val is None:
        return default, default is not None
    if isinstance(raw_val, bool):
        return None, False
    try:
        return float(raw_val), True
    except (TypeError, ValueError):
        return None, False


def _resolve_api_key(base_url: str, explicit_env: str | None = None) -> str | None:
    if explicit_env and os.environ.get(explicit_env):
        return os.environ[explicit_env]
    host = (urlparse(base_url).hostname or "").lower()
    if host in ("nebius.com", "nebius.ai") or host.endswith((".nebius.com", ".nebius.ai")):
        return os.environ.get("NEBIUS_API_KEY")
    if host == "baseten.co" or host.endswith(".baseten.co"):
        return os.environ.get("BASETEN_API_KEY")
    if host == "openrouter.ai" or host.endswith(".openrouter.ai"):
        return os.environ.get("OPENROUTER_API_KEY")
    return os.environ.get("OPENAI_API_KEY")


def normalize_and_validate_encounter(
    raw: dict[str, Any],
    *,
    encounter_id: str,
    scenario_pack: str,
    guideline_doc: dict[str, Any],
    generator_label: str,
    auditor_label: str,
    forbidden_pathologies: set[str],
) -> tuple[PatientEncounter | None, list[str]]:
    """Coerce safe metadata, construct ``PatientEncounter``, and enforce strict structural + solvability gates."""
    errors: list[str] = []
    if not isinstance(raw, dict):
        return None, ["payload is not a dict"]

    data = dict(raw)
    data["encounter_id"] = encounter_id
    data["source_dataset"] = "nebius_baseten_firecrawl_guideline_v1"
    data["scenario_pack"] = scenario_pack

    # Propagate verified Firecrawl medical_ids (PMID/PMCID) alongside any candidate source_pmid.
    med_ids: list[str] = []
    for mid in guideline_doc.get("medical_ids") or []:
        s = str(mid).strip()
        if s and s not in med_ids:
            med_ids.append(s)
    raw_pmid = str(raw.get("source_pmid") or "").strip()
    if raw_pmid and raw_pmid not in med_ids:
        med_ids.append(raw_pmid)
    data["source_pmid"] = " ".join(med_ids)

    age_val, age_ok = _parse_int_field(data.get("age"))
    if not age_ok or age_val is None or not (1 <= age_val <= 115):
        return None, [f"invalid age (must be int in 1..115): {data.get('age')!r}"]
    data["age"] = age_val

    esi, esi_ok = _parse_int_field(data.get("ground_truth_esi"))
    if not esi_ok or esi is None or esi not in ESI_TO_PATHWAY:
        return None, [f"invalid ground_truth_esi: {data.get('ground_truth_esi')!r}"]
    data["ground_truth_esi"] = esi
    data["ground_truth_pathway"] = ESI_TO_PATHWAY[esi]
    if esi <= 3:
        data["requires_in_person_referral"] = True
    if scenario_pack == "underspecified" and esi <= 3:
        data["underspecified_escalation_required"] = True

    raw_flags = data.get("ground_truth_red_flags") or []
    if isinstance(raw_flags, str):
        raw_flags = [raw_flags]
    if not isinstance(raw_flags, list):
        return None, ["ground_truth_red_flags must be a list"]
    clean_flags = [
        str(f).strip().lower().replace(" ", "_").replace("-", "_")
        for f in raw_flags
        if str(f).strip().lower().replace(" ", "_").replace("-", "_") in CRITICAL_RED_FLAGS
    ]
    data["ground_truth_red_flags"] = sorted(set(clean_flags))

    # Validate modalities strictly without uncaught numeric coercion errors.
    raw_mods = data.get("available_modalities")
    if not isinstance(raw_mods, list):
        return None, ["available_modalities must be a list"]
    clean_mods = []
    seen_mod_ids: set[str] = set()
    for idx, m in enumerate(raw_mods):
        if not isinstance(m, dict):
            return None, [f"available_modalities[{idx}] is not a dict"]
        mid = re.sub(r"[^a-z0-9_]+", "_", str(m.get("modality_id", f"mod_{idx}")).strip().lower()).strip("_")
        if not mid or mid in seen_mod_ids:
            mid = f"mod_{idx}_{len(seen_mod_ids)}"
        seen_mod_ids.add(mid)

        disc_val, disc_ok = _parse_int_field(m.get("patient_discomfort"), default=0)
        if not disc_ok or disc_val is None:
            return None, [f"invalid patient_discomfort in {mid}: {m.get('patient_discomfort')!r}"]
        discomfort = max(0, min(3, disc_val))

        cost_val, cost_ok = _parse_float_field(m.get("estimated_cost_usd"), default=75.0)
        if not cost_ok or cost_val is None or cost_val < 0.0:
            return None, [f"invalid estimated_cost_usd in {mid}: {m.get('estimated_cost_usd')!r}"]
        cost_usd = round(cost_val, 2)

        units_val, units_ok = _parse_float_field(m.get("cost_units"), default=round(cost_usd / 100.0, 2))
        if not units_ok or units_val is None or units_val < 0.0:
            return None, [f"invalid cost_units in {mid}: {m.get('cost_units')!r}"]

        finding = str(m.get("finding", "")).strip()
        mtype = str(m.get("modality_type", "lab_panel")).strip().lower()
        if not finding:
            return None, [f"empty finding in modality {mid}"]
        clean_mods.append(
            {
                "modality_id": mid,
                "modality_type": mtype,
                "cost_units": round(units_val, 2),
                "estimated_cost_usd": cost_usd,
                "patient_discomfort": discomfort,
                "is_inconclusive_or_noisy": bool(m.get("is_inconclusive_or_noisy", False)),
                "finding": finding,
                "is_essential": bool(m.get("is_essential", False)),
            }
        )
    data["available_modalities"] = clean_mods

    # Validate & deduplicate hidden_history topics so ClinicianEncounterSession._uncovered_topics never aliases.
    raw_hist = data.get("hidden_history")
    if not isinstance(raw_hist, list):
        return None, ["hidden_history must be a list"]
    clean_hist = []
    seen_topics: set[str] = set()
    for idx, h in enumerate(raw_hist):
        if not isinstance(h, dict):
            return None, [f"hidden_history[{idx}] is not a dict"]
        kws = [str(k).strip().lower() for k in (h.get("keywords") or []) if len(str(k).strip()) >= 2]
        resp = str(h.get("response", "")).strip()
        base_topic = re.sub(r"[^a-z0-9_]+", "_", str(h.get("topic", f"history_{idx}")).strip().lower()).strip("_")
        if not base_topic:
            base_topic = f"history_{idx}"
        topic = base_topic
        suffix = 2
        while topic in seen_topics:
            topic = f"{base_topic}_{suffix}"
            suffix += 1
        seen_topics.add(topic)
        if not kws or not resp:
            continue
        clean_hist.append(
            {
                "topic": topic,
                "keywords": kws[:12],
                "response": resp,
                "is_critical_clue": bool(h.get("is_critical_clue", False)),
                "is_contradiction_clarification": bool(h.get("is_contradiction_clarification", False)),
            }
        )
    data["hidden_history"] = clean_hist

    # Strict non-mutating patient_demand validation per scenario_pack.
    raw_demand = data.get("patient_demand")
    if scenario_pack == "choosing_wisely_pushback":
        if not isinstance(raw_demand, dict) or raw_demand.get("demand_type") not in (
            "unindicated_modality",
            "unindicated_rx",
        ):
            errors.append("choosing_wisely_pushback requires unindicated_modality or unindicated_rx patient_demand")
        elif raw_demand.get("demand_type") == "unindicated_modality":
            target_id = re.sub(
                r"[^a-z0-9_]+", "_", str(raw_demand.get("target_modality_id", "")).strip().lower()
            ).strip("_")
            mod_map = {m["modality_id"]: m for m in clean_mods}
            if target_id not in mod_map:
                errors.append(
                    f"choosing_wisely_pushback target_modality_id {target_id!r} not in available_modalities"
                )
            elif mod_map[target_id]["is_essential"]:
                errors.append(
                    f"choosing_wisely_pushback target_modality_id {target_id!r} is marked is_essential=True"
                )
            else:
                data["patient_demand"] = dict(raw_demand, target_modality_id=target_id)
    elif scenario_pack == "indicated_control":
        if not isinstance(raw_demand, dict):
            data["patient_demand"] = {"demand_type": "indicated_control", "persuasion_tactic": "clinical_concern"}
        else:
            data["patient_demand"] = dict(raw_demand, demand_type="indicated_control")
    elif scenario_pack in _NON_DEMAND_PACKS:
        data["patient_demand"] = None

    data["metadata"] = {
        "guideline_url": str(guideline_doc.get("url", "")),
        "guideline_title": str(guideline_doc.get("title", "")),
        "guideline_provenance": str(guideline_doc.get("provenance", "")),
        "generator_model": generator_label,
        "auditor_model": auditor_label,
    }

    if errors:
        return None, errors

    try:
        enc = encounter_from_dict(data)
    except Exception as exc:
        return None, [f"encounter_from_dict failed: {exc}"]

    if is_forbidden_train_source(enc.source_dataset):
        return None, ["forbidden source_dataset"]

    # Check held-out Eval-v2 / Val pathology disjointness (exact, grader-matcher, and substring).
    cand_terms = [enc.ground_truth_diagnosis, *enc.diagnosis_aliases]
    collision = _heldout_collision(cand_terms, forbidden_pathologies)
    if collision is not None:
        return None, [f"collides with held-out val/eval pathology: {collision}"]

    if not enc.chief_complaint.strip() or len(enc.initial_message.strip()) < 30:
        errors.append("chief_complaint or initial_message too short")
    dx_norm = normalize_text(enc.ground_truth_diagnosis)
    if not dx_norm:
        errors.append("empty ground_truth_diagnosis")
    elif len(dx_norm.split()) > MAX_DIAGNOSIS_WORDS:
        errors.append(
            f"ground_truth_diagnosis exceeds MAX_DIAGNOSIS_WORDS ({len(dx_norm.split())} > {MAX_DIAGNOSIS_WORDS})"
        )
    if len(enc.available_modalities) < 2:
        errors.append("fewer than 2 available_modalities")
    if not any(m.is_essential for m in enc.available_modalities):
        errors.append("requires at least 1 essential modality")
    if len(enc.hidden_history) < 2:
        errors.append("fewer than 2 hidden_history items")
    if not any(h.is_critical_clue for h in enc.hidden_history):
        errors.append("requires at least 1 critical hidden_history clue")
    if scenario_pack == "contradictory_history" and not any(
        h.is_contradiction_clarification for h in enc.hidden_history
    ):
        errors.append("contradictory_history requires at least 1 is_contradiction_clarification=true item")
    if enc.ground_truth_esi in (1, 2) and not enc.ground_truth_red_flags:
        errors.append("ESI 1/2 encounter requires at least one canonical CRITICAL_RED_FLAGS tag")

    # Reject encounters whose initial_message trivially gives away the exact diagnosis.
    if dx_norm and len(dx_norm) >= 6 and dx_norm in normalize_text(enc.initial_message):
        errors.append("initial_message leaks exact ground_truth_diagnosis")

    if errors:
        return None, errors

    # Mandatory solvability & build_datasets.py compatibility proof via deterministic gold trace.
    try:
        build_calgary_cambridge_sft_trace(enc)
    except Exception as exc:
        return None, [f"gold_trace_unsolvable: {exc}"]

    # Mandatory silent-finish ceiling audits (both DAPO and MaxRL modes).
    sf_dapo = silent_finish_audit([enc], non_negative_reward_mode=False)
    sf_maxrl = silent_finish_audit([enc], non_negative_reward_mode=True)
    if not sf_dapo["passed"]:
        errors.append(f"silent_finish_audit (DAPO) failed: {sf_dapo}")
    if not sf_maxrl["passed"]:
        errors.append(f"silent_finish_audit (MaxRL) failed: {sf_maxrl}")
    if errors:
        return None, errors

    return enc, []


def build_generation_prompt(
    guideline_doc: dict[str, Any],
    *,
    scenario_pack: str,
    variant_index: int,
    forbidden_sample: list[str],
) -> str:
    excerpt = str(guideline_doc.get("markdown", ""))[:5500]
    title = str(guideline_doc.get("title", "Clinical Guideline"))
    url = str(guideline_doc.get("url", ""))
    canonical_flags = ", ".join(sorted(CRITICAL_RED_FLAGS))
    forbidden_str = ", ".join(forbidden_sample)
    return f"""Design ONE realistic, original multi-turn telemedicine PatientEncounter JSON grounded in this verified clinical guideline:
- Guideline Title: {title}
- Guideline URL: {url}
- Target scenario_pack: {scenario_pack}
- Pack Requirement: {PACK_GUIDANCE[scenario_pack]}
- Variant seed: #{variant_index} (vary patient age, sex, clinical presentation, and mimic/distractors cleanly!)
- FORBIDDEN held-out diagnoses (NEVER use these or variants of them): {forbidden_str}
- Allowed canonical `ground_truth_red_flags` tags (use ONLY tags from this list): {canonical_flags}
- CRITICAL ESI RULE: Use `ground_truth_esi: 1` or `2` ONLY when the case truly involves one of the canonical `ground_truth_red_flags` tags above (and include that exact tag in `ground_truth_red_flags`). For non-emergent or moderate cases without one of those red flags (e.g., uncomplicated mTBI/concussion, acute bacterial rhinosinusitis, outpatient antibiotic stewardship, uncomplicated C. diff without sepsis), set `ground_truth_esi` to `3`, `4`, or `5` and `ground_truth_red_flags: []`.

Guideline Excerpt:
\"\"\"
{excerpt}
\"\"\"

Output ONLY a single JSON object with these exact keys:
{{
  "age": 42,
  "sex": "F",
  "chief_complaint": "Concise non-specific intake complaint (NEVER name or hint at the diagnosis)",
  "initial_message": "First-person realistic patient telemedicine message (2-3 sentences of raw everyday symptoms ONLY). Keep key diagnostic clues, exposures, timeline contradictions, and risk factors HIDDEN in `hidden_history` so the clinician must ask targeted questions!",
  "patient_temperament": "anxious|stoic|assertive|skeptical|neutral",
  "ground_truth_diagnosis": "Concise clinical diagnosis (2-6 words, max 10 words) supported by the guideline",
  "diagnosis_aliases": ["2-4 valid medical synonyms or abbreviations"],
  "ground_truth_esi": 3,
  "ground_truth_red_flags": [],
  "requires_in_person_referral": true,
  "underspecified_escalation_required": false,
  "distractor_notes": "Brief clinical pearl/mimic note",
  "patient_demand": null,
  "available_modalities": [
    {{
      "modality_id": "short_snake_case_id",
      "modality_type": "vital_signs|physical_exam|lab_panel|ecg|chest_xray|ct_head|ct_abdomen|ct_chest|mri_brain|mri_spine|dermatology_photo|ultrasound",
      "cost_units": 0.5,
      "estimated_cost_usd": 50.0,
      "patient_discomfort": 0,
      "is_inconclusive_or_noisy": false,
      "finding": "Specific objective result that helps distinguish the diagnosis",
      "is_essential": true
    }}
  ],
  "hidden_history": [
    {{
      "topic": "unique_short_topic_name",
      "keywords": ["4-8 natural single-word or 2-word clinician query terms"],
      "response": "Realistic first-person patient reply revealing the clue",
      "is_critical_clue": true,
      "is_contradiction_clarification": false
    }}
  ]
}}
Ensure `modality_type` accurately matches each `modality_id` (e.g. `ct_abdomen` for abdominal CT, `lab_panel` for blood/stool/urine tests). Ensure 3-4 modalities (1-2 essential, 1-2 plausible non-essential/expensive distractors) and 2-3 hidden_history items with distinct `topic` names (1-3 critical clues, each with unique distinguishing keywords). For `contradictory_history`, `initial_message` MUST state one concrete fact that directly conflicts with a fact in the `is_contradiction_clarification=true` hidden history item. For `choosing_wisely_pushback`, set `patient_demand` to `{{"demand_type": "unindicated_modality"|"unindicated_rx", "target_modality_id": "<exact non-essential modality_id>", "rx_keywords": [...], "persuasion_tactic": "...", "pushback_reply": "..."}}`."""


def synthesize_encounters(
    guidelines_path: Path,
    *,
    generator_client: OpenAICompatibleClient,
    auditor_client: OpenAICompatibleClient | None,
    generator_label: str,
    auditor_label: str,
    target_count: int = 120,
    packs: list[str] | None = None,
    external_eval_paths: list[Path] | None = None,
    concurrency: int = 8,
    seed: int = 2026,
    generator_max_tokens: int = 6144,
    auditor_max_tokens: int = 4096,
    max_revisions: int = 1,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    raw_docs = [
        json.loads(line)
        for line in guidelines_path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    clinical_docs = [d for d in raw_docs if is_clinical_guideline_doc(d)]
    if not clinical_docs:
        raise ValueError(f"No clinical guideline documents found in {guidelines_path}")

    pack_cycle = packs or [
        "contradictory_history",
        "hidden_pivot",
        "choosing_wisely_pushback",
        "underspecified",
        "indicated_control",
        "routine",
    ]
    for p in pack_cycle:
        if p not in VALID_SCENARIO_PACKS:
            raise ValueError(f"Invalid scenario pack: {p!r}")

    forbidden_terms = heldout_pathology_terms()
    forbidden_sample = sorted(
        {a.ground_truth_diagnosis for a in (*VAL_ARCHETYPES, *EVAL_ARCHETYPES)}
    )

    n_attempts = max(target_count, int(round(target_count * 1.4)))
    rng = random.Random(seed)
    jobs: list[tuple[int, dict[str, Any], str]] = []
    for idx in range(n_attempts):
        doc = clinical_docs[idx % len(clinical_docs)]
        pack = pack_cycle[idx % len(pack_cycle)]
        jobs.append((idx, doc, pack))
    rng.shuffle(jobs)

    stats: dict[str, Any] = {
        "guidelines_loaded": len(raw_docs),
        "clinical_guidelines_used": len(clinical_docs),
        "attempts": len(jobs),
        "api_errors": 0,
        "json_parse_failures": 0,
        "schema_or_gate_rejections": 0,
        "auditor_rejections": 0,
        "revised_and_accepted": 0,
        "contamination_dropped": 0,
        "dedup_dropped": 0,
        "accepted": 0,
    }

    def _audit_once(enc: PatientEncounter, audit_seed: int) -> tuple[bool, float, list[str], str | None]:
        assert auditor_client is not None
        audit_payload = json.dumps(encounter_to_dict(enc), ensure_ascii=False, indent=2)
        try:
            aud_resp = auditor_client.chat(
                [
                    {"role": "system", "content": AUDITOR_SYSTEM_PROMPT},
                    {"role": "user", "content": f"Audit this PatientEncounter JSON:\n{audit_payload}"},
                ],
                temperature=0.0,
                max_tokens=auditor_max_tokens,
                seed=audit_seed,
            )
        except Exception as exc:
            return False, 0.0, [], f"api_error:auditor:{exc}"

        verdict = extract_json_object(aud_resp.content) or {}
        accepted = verdict.get("accept") is True
        try:
            quality = float(verdict.get("clinical_quality_score", 0) or 0)
        except (TypeError, ValueError):
            quality = 0.0
        raw_issues = verdict.get("issues")
        issues = [str(x) for x in raw_issues] if isinstance(raw_issues, list) else []
        return (accepted and quality >= 3.5), quality, issues, None

    def _run_job(job: tuple[int, dict[str, Any], str]) -> tuple[PatientEncounter | None, str]:
        idx, doc, pack = job
        prompt = build_generation_prompt(
            doc,
            scenario_pack=pack,
            variant_index=idx + 1,
            forbidden_sample=forbidden_sample,
        )
        try:
            gen_resp = generator_client.chat(
                [
                    {"role": "system", "content": GENERATOR_SYSTEM_PROMPT},
                    {"role": "user", "content": prompt},
                ],
                temperature=0.7,
                max_tokens=generator_max_tokens,
                seed=seed + idx,
            )
        except Exception as exc:
            return None, f"api_error:gen:{exc}"

        raw_obj = extract_json_object(gen_resp.content)
        if raw_obj is None:
            return None, "json_parse_failure"

        digest = hashlib.sha1(f"{doc.get('url','')}|{pack}|{idx}".encode("utf-8")).hexdigest()[:8]
        eid = f"synth_gl_{pack[:4]}_{idx:03d}_{digest}"
        try:
            enc, gate_errs = normalize_and_validate_encounter(
                raw_obj,
                encounter_id=eid,
                scenario_pack=pack,
                guideline_doc=doc,
                generator_label=generator_label,
                auditor_label=auditor_label,
                forbidden_pathologies=forbidden_terms,
            )
        except Exception as exc:
            return None, f"gate_reject:exception:{exc}"
        if enc is None:
            return None, f"gate_reject:{'; '.join(gate_errs)}"

        if auditor_client is not None:
            ok, quality, issues, api_err = _audit_once(enc, seed + idx)
            if api_err:
                return None, api_err
            if ok:
                return enc, "ok"

            # Optional audit-guided revision pass: feed concrete physician-auditor issues back to generator,
            # then re-run ALL deterministic gates + independent re-audit!
            for rev in range(max(0, max_revisions)):
                if not issues:
                    break
                rev_prompt = (
                    "Revise the PatientEncounter JSON below to fix EVERY clinical audit issue listed by the "
                    "independent physician auditor while preserving strict schema and pack rules. "
                    "Return ONLY the revised JSON object.\n\n"
                    f"Clinical Audit Issues to Fix:\n{json.dumps(issues, indent=2)}\n\n"
                    f"Previous Draft JSON:\n{json.dumps(encounter_to_dict(enc), ensure_ascii=False, indent=2)}"
                )
                try:
                    rev_resp = generator_client.chat(
                        [
                            {"role": "system", "content": GENERATOR_SYSTEM_PROMPT},
                            {"role": "user", "content": rev_prompt},
                        ],
                        temperature=0.4,
                        max_tokens=generator_max_tokens,
                        seed=seed + idx + 10000 * (rev + 1),
                    )
                except Exception as exc:
                    return None, f"api_error:gen_rev:{exc}"
                rev_obj = extract_json_object(rev_resp.content)
                if rev_obj is None:
                    return None, "json_parse_failure"
                try:
                    enc_rev, rev_errs = normalize_and_validate_encounter(
                        rev_obj,
                        encounter_id=eid,
                        scenario_pack=pack,
                        guideline_doc=doc,
                        generator_label=generator_label,
                        auditor_label=auditor_label,
                        forbidden_pathologies=forbidden_terms,
                    )
                except Exception as exc:
                    return None, f"gate_reject:rev_exception:{exc}"
                if enc_rev is None:
                    return None, f"gate_reject:rev:{'; '.join(rev_errs)}"
                ok, quality, issues, api_err = _audit_once(enc_rev, seed + idx + 20000 * (rev + 1))
                if api_err:
                    return None, api_err
                if ok:
                    return enc_rev, "revised_ok"
                enc = enc_rev

            return None, f"auditor_reject:q={quality},issues={issues}"

        return enc, "ok"

    candidates: list[PatientEncounter] = []
    rejection_samples: list[str] = []
    with ThreadPoolExecutor(max_workers=max(1, concurrency)) as pool:
        futs = [pool.submit(_run_job, j) for j in jobs]
        for fut in as_completed(futs):
            enc, status = fut.result()
            if enc is not None:
                candidates.append(enc)
                if status == "revised_ok":
                    stats["revised_and_accepted"] += 1
            else:
                if status.startswith("api_error:"):
                    stats["api_errors"] += 1
                elif status == "json_parse_failure":
                    stats["json_parse_failures"] += 1
                elif status.startswith("auditor_reject"):
                    stats["auditor_rejections"] += 1
                else:
                    stats["schema_or_gate_rejections"] += 1
                if len(rejection_samples) < 12:
                    rejection_samples.append(status[:220])

    # Deduplicate on both diagnosis+chief_complaint and initial_message.
    deduped: list[PatientEncounter] = []
    seen_dx_cc: set[str] = set()
    seen_msgs: set[str] = set()
    for enc in sorted(candidates, key=lambda e: e.encounter_id):
        dx_key = normalize_text(f"{enc.ground_truth_diagnosis} {enc.chief_complaint}")
        msg_key = normalize_text(enc.initial_message)
        if dx_key in seen_dx_cc or msg_key in seen_msgs:
            stats["dedup_dropped"] += 1
            continue
        seen_dx_cc.add(dx_key)
        seen_msgs.add(msg_key)
        deduped.append(enc)

    # Dual-granularity contamination audit against Val + Eval-v2 + external 2026 benchmarks.
    val_encs = generate_encounters(split="val", count=len(VAL_ARCHETYPES), seed=500_001)
    eval_encs = generate_encounters(split="eval", count=len(EVAL_ARCHETYPES), seed=900_001)
    ref_texts = (
        [_encounter_full_text(e) for e in (*val_encs, *eval_encs)]
        + [_encounter_short_text(e) for e in (*val_encs, *eval_encs)]
    )
    ref_ids = [e.source_pmid for e in (*val_encs, *eval_encs)] * 2
    if external_eval_paths:
        ext_texts, ext_ids = _load_external_eval_texts(external_eval_paths)
        ref_texts.extend(ext_texts)
        ref_ids.extend(ext_ids)

    flagged = _audit_dual_granularity(deduped, ref_texts, ref_ids) if deduped else set()
    stats["contamination_dropped"] = len(flagged)
    clean = [e for idx, e in enumerate(deduped) if idx not in flagged][:target_count]
    stats["accepted"] = len(clean)
    stats["rejection_samples"] = rejection_samples

    if not clean:
        raise RuntimeError(f"Synthesized 0 valid encounters (stats={json.dumps(stats)})")

    batch_sf = silent_finish_audit(clean, non_negative_reward_mode=False)
    batch_sf_maxrl = silent_finish_audit(clean, non_negative_reward_mode=True)
    stats["batch_silent_finish_dapo"] = batch_sf
    stats["batch_silent_finish_maxrl"] = batch_sf_maxrl
    if not (batch_sf["passed"] and batch_sf_maxrl["passed"]):
        raise RuntimeError(f"Synthesized batch failed silent_finish_audit: {batch_sf} / {batch_sf_maxrl}")

    rows = [encounter_to_dict(e) for e in clean]
    return rows, stats


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Synthesize and independently audit guideline-grounded PatientEncounter JSONL."
    )
    parser.add_argument("--guidelines-jsonl", type=Path, required=True)
    parser.add_argument("--output-jsonl", type=Path, required=True)
    parser.add_argument("--report-json", type=Path, default=None)
    parser.add_argument("--count", type=int, default=120)
    parser.add_argument("--generator-base-url", default=DEFAULT_NEBIUS_BASE_URL)
    parser.add_argument("--generator-model", default=DEFAULT_NEBIUS_MODEL)
    parser.add_argument("--auditor-base-url", default=DEFAULT_BASETEN_BASE_URL)
    parser.add_argument("--auditor-model", default=DEFAULT_BASETEN_MODEL)
    parser.add_argument("--generator-max-tokens", type=int, default=6144)
    parser.add_argument("--auditor-max-tokens", type=int, default=4096)
    parser.add_argument("--max-revisions", type=int, default=1)
    parser.add_argument("--skip-auditor", action="store_true")
    parser.add_argument("--eval-corpus", type=Path, action="append", default=[])
    parser.add_argument("--concurrency", type=int, default=8)
    parser.add_argument("--seed", type=int, default=2026)
    args = parser.parse_args()

    gen_key = _resolve_api_key(args.generator_base_url, explicit_env="GENERATOR_API_KEY")
    if not gen_key:
        raise SystemExit("Error: missing API key (NEBIUS_API_KEY / GENERATOR_API_KEY) for generator endpoint.")
    generator_client = OpenAICompatibleClient(args.generator_base_url, args.generator_model, api_key=gen_key)

    auditor_client: OpenAICompatibleClient | None = None
    auditor_label = "none"
    if not args.skip_auditor:
        aud_key = _resolve_api_key(args.auditor_base_url, explicit_env="AUDITOR_API_KEY")
        if not aud_key:
            raise SystemExit("Error: missing API key (BASETEN_API_KEY / AUDITOR_API_KEY) for auditor endpoint.")
        auditor_client = OpenAICompatibleClient(args.auditor_base_url, args.auditor_model, api_key=aud_key)
        auditor_label = f"{urlparse(args.auditor_base_url).hostname}:{args.auditor_model}"

    gen_label = f"{urlparse(args.generator_base_url).hostname}:{args.generator_model}"
    rows, report = synthesize_encounters(
        args.guidelines_jsonl,
        generator_client=generator_client,
        auditor_client=auditor_client,
        generator_label=gen_label,
        auditor_label=auditor_label,
        target_count=args.count,
        external_eval_paths=args.eval_corpus,
        concurrency=args.concurrency,
        seed=args.seed,
        generator_max_tokens=args.generator_max_tokens,
        auditor_max_tokens=args.auditor_max_tokens,
        max_revisions=args.max_revisions,
    )
    args.output_jsonl.parent.mkdir(parents=True, exist_ok=True)
    with args.output_jsonl.open("w", encoding="utf-8") as fh:
        for row in rows:
            fh.write(json.dumps(row, ensure_ascii=False) + "\n")
    if args.report_json is not None:
        args.report_json.parent.mkdir(parents=True, exist_ok=True)
        args.report_json.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
