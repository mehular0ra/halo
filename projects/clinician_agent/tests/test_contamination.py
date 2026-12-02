"""Unit tests for v2.1 contamination guard (compact stems, canary, PMID/URL, 13-gram span, TF-IDF cosine)."""

from __future__ import annotations

from projects.clinician_agent.data.contamination import (
    FORBIDDEN_CANARY_STRINGS,
    audit_contamination,
    is_forbidden_train_source,
)


def test_clean_split_passes_zero_hits_and_avoids_boilerplate_8gram_false_positive() -> None:
    # Shared 11-token boilerplate opening across two completely unrelated full clinical vignettes
    # MUST NOT trigger false positives under span_ngram_size=13 or eval_containment!
    train = [
        (
            "A 45-year-old man presents to the emergency department with three days of right wrist pain "
            "and swelling after playing tennis; vitals are normal, no numbness, and radiographs show no fracture."
        ),
        (
            "A 62-year-old woman with hypertension reports bilateral ankle edema worsening over two weeks "
            "after increasing her amlodipine dose; lungs are clear and BNP is normal."
        ),
    ]
    eval_set = [
        (
            "A 45-year-old man presents to the emergency department with sudden thunderclap headache, "
            "photophobia, vomiting, and marked neck stiffness reaching peak severity within thirty seconds of lifting."
        ),
    ]
    hits = audit_contamination(
        train,
        eval_set,
        train_sources=["aai530-group6/ddxplus", "FreedomIntelligence/PubMedVision"],
    )
    assert hits == []


def test_blocks_all_forbidden_2026_benchmarks_and_compact_stem_variants() -> None:
    # WARN-4: Includes compact alphanumeric variants without punctuation (OpenPatients, PMCPatients, CareBench).
    for bad in (
        "TsinghuaC3I/MedXpertQA",
        "openai/healthbench",
        "openai/healthbench-professional",
        "shzyk/DiagnosisArena",
        "ningkko/CARE-Bench",
        "ningkko/CareBench",
        "handler9/NOTA-Benchmark",
        "FreedomIntelligence/medical-o1-reasoning-SFT",
        "ncbi/Open-Patients",
        "ncbi/OpenPatients",
        "zhengyun21/PMC-Patients",
        "zhengyun21/PMCPatients",
        "MedRAG/statpearls",
        "GBaker/MedQA-USMLE-4-options",
    ):
        assert is_forbidden_train_source(bad), f"Expected forbidden source: {bad}"

    for good in (
        "aai530-group6/ddxplus",
        "FreedomIntelligence/PubMedVision",
        "procedural_train_v2",
        "firecrawl_us_federal_public_domain",
    ):
        assert not is_forbidden_train_source(good), f"Unexpectedly blocked clean source: {good}"


def test_detects_canary_pmid_pubmed_url_exact_embedded_and_paraphrased_tfidf_duplicates() -> None:
    eval_item = (
        "A 58-year-old diabetic male presents with epigastric burning pain, cold diaphoresis, "
        "inferior ST elevation in leads II III aVF, and elevated troponin after dinner. "
        "PMC9876543 https://pubmed.ncbi.nlm.nih.gov/38123456/"
    )
    paraphrase = (
        "Epigastric burning pain with cold diaphoresis after dinner in a 58-year-old diabetic male; "
        "elevated troponin and inferior ST elevation in leads II III aVF."
    )
    long_embedded_sft = (
        "System: You are a telemedicine doctor conducting an interactive remote consultation. "
        + eval_item
        + " Doctor: Order ECG immediately and call EMS for emergent PCI."
    )
    train = [
        eval_item,  # 0: exact_hash + pmid_overlap
        paraphrase,  # 1: tfidf_near_dup / eval_containment
        long_embedded_sft,  # 2: eval_containment + pmid_overlap
        f"Benign case accidentally containing canary {FORBIDDEN_CANARY_STRINGS[0]}.",  # 3: canary_string
        "Completely unrelated dermatology case citing PMC9876543 from the same paper.",  # 4: pmid_overlap (PMCID)
        "Unrelated case from a forbidden benchmark.",  # 5: forbidden_source
        "Unrelated ophthalmology case linking PMID: 38123456 directly.",  # 6: pmid_overlap via PubMed URL -> PMID!
    ]
    hits = audit_contamination(
        train,
        [eval_item],
        train_sources=[
            "procedural_train_v2",
            "procedural_train_v2",
            "procedural_train_v2",
            "procedural_train_v2",
            "firecrawl_pmc_cc_by_or_cc0",
            "shzyk/DiagnosisArena",
            "firecrawl_pmc_cc_by_or_cc0",
        ],
    )
    by_idx = {(h.train_index, h.match_type) for h in hits}
    assert (0, "exact_hash") in by_idx
    assert any(h.train_index == 1 and h.match_type in ("tfidf_near_dup", "eval_containment", "ngram_near_dup") for h in hits)
    assert (2, "eval_containment") in by_idx
    assert (3, "canary_string") in by_idx
    assert (4, "pmid_overlap") in by_idx
    assert (5, "forbidden_source") in by_idx
    assert (6, "pmid_overlap") in by_idx
