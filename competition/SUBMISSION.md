# Submission

<!-- One page at most. This file says in words what submission.yaml says in fields, so keep the two in step:
update this file in the same commit as the manifest, and state no number here that the manifest does not hold. -->

## Track

- Track: `ft-gemma`
- Model: `google/gemma-4-26B-A4B-it`
- Category (optimization tracks): N/A (post-training track)
- Reference row (optimization tracks): N/A (post-training track)
- Best-use tracks: `white-circle`, `firecrawl`, `modal`, `baseten`, `nebius`, `openrouter`, `lovable`
- Team lead: `@mehular0ra`
- Branch of the public fork that holds the final code: `work`

## What changed and why

OpenClinician post-trains `google/gemma-4-26B-A4B-it` with Halo 1.3.0 (Stage 1 LoRA SFT followed by Stage 2 Async Environmental GRPO with White Circle full-trajectory clinical safety policies) to turn a general-purpose MoE model into an interactive telemedicine clinician agent. Rather than answering static multiple-choice questions, the agent actively gathers missing patient history, orders targeted labs/exams, inspects structured multimodal imaging reports, screens life-threatening red flags, and outputs calibrated ESI 1–5 triage and management plans.

## Result

_Pending measured 3-seed baseline and post-trained evaluation runs._

## How to reproduce

```bash
# Unit & contamination verification (CPU, token-free)
PYTHONPATH=. pytest projects/clinician_agent/tests -v

# Self-contained token-free core evaluation inside Halo's public training image (writes outside repo tree)
PYTHONPATH=. python3 -m projects.clinician_agent.eval.run_eval --backend hf --suite core --model google/gemma-4-26B-A4B-it --seeds 42 --nota-limit 60 --gsm8k-limit 30 --output-dir /tmp/openclinician_eval
```

## What it builds on

- Halo 1.3.0 (`whitecircle/halo`, `competition` branch)
- `google/gemma-4-26B-A4B-it` (Apache-2.0)
- Prior author triage safety scoring design (`clinical-triage-env`)
- Clean, open-license training sources (`aai530-group6/ddxplus` CC-BY-4.0, `FreedomIntelligence/PubMedVision` Apache-2.0, Firecrawl US federal `.gov` guidelines + verified `CC-BY`/`CC0` PMC articles, and a disjoint procedural 6-pack clinical consultation curriculum — strictly excluding `ncbi/Open-Patients` / `PMC-Patients` / StatPearls).
- Public 2026 evaluation benchmarks: `OpenClinician-Eval-v2`, Stanford `MedQA-NOTA` (MIT), `DiagnosisArena` (MIT), `MedXpertQA-Text` (MIT), `CARE-Bench` (public test 1), `HealthBench-Professional` (MIT, writeup LLM-judged), and `openai/gsm8k` + instruction-following general regression guard (MIT).

## Limits

_Pending post-training evaluation and general-capability regression audit._

## Acknowledgment

<!-- Filled once per participant, after reading the Competition Terms and the README of this branch. -->

- Rules read and accepted by: `@mehular0ra`, 2026-12-01 (teammates' handles and dates to be added upon onboarding)
