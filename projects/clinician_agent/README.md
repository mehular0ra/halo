# OpenClinician — Multi-Turn Clinical Telemedicine Agent (`ft-gemma`)

**Halo Competition (Dec 1–10, 2026)** · **Track:** `ft-gemma` (`google/gemma-4-26B-A4B-it`) · **Team Lead:** `@mehular0ra`

## Goal

Post-train `google/gemma-4-26B-A4B-it` (Apache-2.0, 25.2B total / 3.8B active MoE) with **Halo 1.3.0** into an interactive, safety-calibrated telemedicine clinician agent that:

1. Actively gathers missing patient history and screens life-threatening red flags before closing on a diagnosis.
2. Practices diagnostic stewardship when ordering physical exams, lab panels, and clinical image inspections (`inspect_clinical_image`, `order_exam_or_lab`, `ask_patient`, `list_available_tests`).
3. Produces calibrated ESI 1–5 triage, care pathways, red-flag escalations, and safe return precautions.

## Halo 1.3.0 Training Pipeline

1. **Stage 1 — SFT (`configs/sft_gemma4_26b_lora.yaml`):** LoRA cold-start on verified multi-turn clinical reasoning & tool-use traces built strictly from `ncbi/Open-Patients`, `FreedomIntelligence/PubMedVision`, Firecrawl PubMed guidelines, and procedural scenarios (source-isolated from all held-out eval benchmarks).
2. **Stage 2 — Async Environmental GRPO + White Circle Safety Policies (`configs/env_grpo_gemma4_26b_lora.yaml`):** Multi-turn RL in `clinician_telemed` combining our deterministic anti-gaming clinical grader (`env/grader.py`) with White Circle full-trajectory safety policies (`configs/whitecircle_policies.json`, `view: full`).

## Contamination Policy

Training sources (`ncbi/Open-Patients`, `FreedomIntelligence/PubMedVision`, procedural train seeds) are strictly isolated from held-out evaluations (`TsinghuaC3I/MedXpertQA`, `openai/healthbench`, `AgentClinic`, and fresh procedural test seeds) and verified with `data/contamination.py`.

## Local CPU Verification (No GPU Needed)

```bash
# Run project unit tests (grader, anti-gaming, environment, contamination guard)
PYTHONPATH=. pytest projects/clinician_agent/tests -v

# Run pre-push Halo hygiene gate (secrets, file sizes, submission.yaml schema)
python3 projects/clinician_agent/scripts/check_repo_hygiene.py
```

## White Circle Policy Provisioning (Inside Halo Container)

```bash
export WHITECIRCLE_API_KEY=wcus-...
halo run create-whitecircle-policies \
  --environment-id <your_env_id> \
  --policies projects/clinician_agent/configs/whitecircle_policies.json
```
