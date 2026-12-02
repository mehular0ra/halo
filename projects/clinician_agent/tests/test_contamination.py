"""Unit tests for contamination guard (source stems, exact hashes, embedded eval containment, span overlap)."""

from __future__ import annotations

from projects.clinician_agent.data.contamination import audit_contamination


def test_clean_split_passes_zero_hits() -> None:
    train = [
        "A 45-year-old woman presents with three days of dysuria and suprapubic discomfort without fever.",
        "A 62-year-old man with hypertension reports bilateral ankle swelling worsening over two weeks.",
    ]
    eval_set = [
        "A 19-year-old college student develops sudden severe headache, photophobia, and neck stiffness.",
    ]
    hits = audit_contamination(train, eval_set, train_sources=["ncbi/Open-Patients", "FreedomIntelligence/PubMedVision"])
    assert hits == []


def test_detects_hub_id_source_stems_exact_embedded_and_near_duplicates() -> None:
    eval_item = "A 58-year-old diabetic male presents with epigastric burning pain and cold diaphoresis after dinner."
    long_embedded_sft = (
        "System: You are a telemedicine doctor conducting an interactive remote consultation. "
        "Please ask focused questions before making a diagnosis and always check red flags. "
        "Patient intake transcript: "
        + eval_item
        + " Doctor: Thank you for reaching out today, let me check your vital signs and order an ECG immediately. "
        "Tool output: ECG shows inferior ST elevation in leads II III aVF. "
        "Final recommendation: Call emergency services immediately and chew aspirin if not contraindicated."
    )
    train = [
        eval_item,  # exact match
        "58-year-old diabetic male presents with epigastric burning pain and cold diaphoresis after dinner tonight!",  # near dup / containment
        long_embedded_sft,  # embedded eval vignette inside long multi-turn trace
        "Completely unrelated dermatology case about benign seborrheic keratosis on the back.",  # Hub ID forbidden source
        "Another unrelated benign case from another heldout dataset.",  # Hub ID forbidden source
    ]
    hits = audit_contamination(
        train,
        [eval_item],
        train_sources=[
            "ncbi/Open-Patients",
            "ncbi/Open-Patients",
            "ncbi/Open-Patients",
            "TsinghuaC3I/MedXpertQA",
            "openai/healthbench",
        ],
    )
    by_idx = {(h.train_index, h.match_type) for h in hits}
    assert (0, "exact_hash") in by_idx
    assert any(h.train_index == 1 and h.match_type in ("eval_containment", "ngram_near_dup") for h in hits)
    assert (2, "eval_containment") in by_idx
    assert (3, "forbidden_source") in by_idx
    assert (4, "forbidden_source") in by_idx
