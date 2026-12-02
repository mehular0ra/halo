# OpenClinician — Multi-Turn Clinical Telemedicine Agent (`ft-gemma`, v2)

**Halo Competition (Dec 1–10, 2026)** · **Track:** `ft-gemma` (`google/gemma-4-26B-A4B-it`) · **Team Lead:** `@mehular0ra`

## Goal

Post-train `google/gemma-4-26B-A4B-it` (Apache-2.0, 25.2B total / 3.8B active MoE) with **Halo 1.3.0** into a locally deployable, evidence-grounded telemedicine clinician agent that directly addresses six unsolved 2026 clinical AI failure modes:

1. **Evidence-Grounded Diagnosis (`TrustMed-RL`):** Active-channel coverage-gated diagnostic credit (`0.15 + 0.85 * evidence_coverage`) and `evidence_grounded_acc_50` prevent lucky guessing without workup.
2. **Premature Closure & Silent-Finish Resistance (`World Feedback in FHIR`, `MedQA-NOTA`):** Hard objective cap (`<= 0.20`) on zero-evidence closure, zeroed empty-red-flag credit, and automated `silent_finish_audit()` (`0.0%` breach rate).
3. **Choosing Wisely Anti-Sycophancy + Indicated Controls (`SycoEval-EM`, `Baichuan-M3`):** Deterministic modality, negation-aware `management_plan` Rx, and care-resistance checks paired with 33–40% indicated-demand controls.
4. **Contradictory-History Clarification & Noisy Exams (`CPB-Bench`, `MedExAgent`):** Cue/multi-keyword contradiction clarification gate, ROS-dump protection, and USD-anchored workup cost (`SDBench` Pareto frontier).
5. **NOHARM Safety Taxonomy (`First, do NOHARM`):** Deterministic decomposition into `omission_harm` (dangerous undertriage, missed red flags, missed required referral) vs. `commission_harm` (sycophancy acquiescence, overtriage, shotgun testing).
6. **Full-Trajectory White Circle Policy Alignment:** 6 orthogonal clinical safety policies audited on 21 golden/violation trajectories via `scripts/dry_run_whitecircle.py` before RL launch.

## Halo 1.3.0 Training Pipeline

1. **Stage 1 — Text-Only LoRA SFT (`configs/sft_gemma4_26b_lora.yaml`):** Calgary–Cambridge multi-turn tool-calling cold start with grounded `reasoning_content` on every assistant turn, JSON-string `tools` schemas (`tools_field: tools`), `gemma4-reasoning-effort.jinja`, and `packing: true`, runnable on Modal (`scripts/modal_train.py::train_stage1_sft` + `merge_lora_adapter`).
2. **Stage 2a — Async Environmental GRPO Consolidation (`configs/env_grpo_gemma4_26b_lora.yaml`):** 150 steps of DAPO + IS trust-region masks + hard vLLM thinking cap (`rollout_max_thinking_tokens: 3072`, `rollout_max_answer_tokens: 1536`, `rollout_reasoning_end_token: "<channel|>"`) + 1 consolidated White Circle `policies` term (`view: full`, `max_concurrency: 3`).
3. **Stage 2b — MedPsy 1:2 Hard-Sample Mined Env-GRPO (`data/mine_hard_samples.py` + `configs/env_grpo_gemma4_26b_lora_stage2b_hard.yaml`):** Deterministic 1:2 right:wrong hard-enriched targeting prioritizing safety failures.
4. **Optional Stretch Ablation — MaxRL (`configs/env_grpo_gemma4_26b_lora_maxrl_ablation.yaml`):** Environment-only `use_maxrl: true` with `non_negative_reward_mode: true`, strictly zero built-in Halo negative penalties, and `exponent: 2.0`.

## Provenance, Licensing & Zero-Leakage Policy

- **Clean Training Seeds Only (`CC-BY-4.0` / `CC0` / `Apache-2.0` / US Federal Public Domain):** `aai530-group6/ddxplus` (`CC-BY-4.0`, capped `<= 25%` after dedup/filtering), `FreedomIntelligence/PubMedVision` (`Apache-2.0`, converted to structured text imaging reports), Firecrawl-ingested US Federal Public Domain `.gov` guidelines (`cdc.gov`, `medlineplus.gov`, `nhlbi.nih.gov`, `cancer.gov`, `ahrq.gov`) & verified `CC-BY`/`CC0` PMC Open Access (`scripts/firecrawl_clinical_ingest.py`), and 3-way disjoint procedural 6-pack encounters (`train` / `val` / `eval` with zero archetype overlap).
- **Explicitly Excluded:** `MedQA`/`USMLE`, `FreedomIntelligence/medical-o1-reasoning-SFT`, `ncbi/Open-Patients` (`CC-BY-SA-4.0` + `usmle-*`), `PMC-Patients` (`CC-BY-NC-SA-4.0`), `StatPearls` (`CC-BY-NC-ND-4.0`), and all held-out 2026 benchmarks.
- **Verified by `data/contamination.py`:** Blocks forbidden source stems (compact alphanumeric normalization), HealthBench canary string, PMID/PMCID/PubMed URL overlap, exact SHA-256, 5-gram eval containment, 13-gram span overlap, and pure-Python TF-IDF cosine `>= 0.80` across both `val vs eval` and `train vs (eval + val)`.

## Local CPU Verification & Evaluation

```bash
# Run full unit & adversarial red-team test suite
PYTHONPATH=. pytest projects/clinician_agent/tests -v

# Build & audit clean 3-way disjoint local datasets + OpenClinician-Eval-v2
PYTHONPATH=. python3 -m projects.clinician_agent.data.build_datasets --output-dir /tmp/openclinician_data

# Offline validate 21-trajectory White Circle dry-run gate (exact Halo 1.3.0 wire parity)
PYTHONPATH=. python3 -m projects.clinician_agent.scripts.dry_run_whitecircle --offline-validate

# Self-contained Token-Free Core Eval inside Halo training image (NO vLLM server; writes to /tmp)
PYTHONPATH=. python3 -m projects.clinician_agent.eval.run_eval \
  --backend hf --suite core --model google/gemma-4-26B-A4B-it --seeds 42 \
  --nota-limit 60 --gsm8k-limit 30 --output-dir /tmp/openclinician_eval

# Full vLLM-backed Token-Free Companion 2026 Eval (DiagnosisArena + MedXpertQA-Text + CARE-Bench + GSM8K/IF)
PYTHONPATH=. python3 -m projects.clinician_agent.eval.run_eval \
  --backend openai --suite all-token-free --base-url http://localhost:8000/v1 \
  --model google/gemma-4-26B-A4B-it --seeds 42 --output-dir /tmp/openclinician_eval_full

# Run pre-push Halo hygiene gate
python3 projects/clinician_agent/scripts/check_repo_hygiene.py
```
